import csv, json, sys
from pathlib import Path
from collections import Counter
from scapy.all import (
    Ether, IP, TCP, UDP, Raw, DNS, DNSQR, wrpcap, rdpcap
)

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

pcap_path = out / "offline_lab_simulation.pcap"
csv_path = out / "ground_truth_flows.csv"

packets = []
flows = []
base_time = 1499428779.0
clock = 0

def save_flow(flow_id, scenario, label, src, dst, proto,
              sport, dport, packet_list):
    global clock

    first_time = None
    last_time = None
    total_bytes = 0

    for pkt in packet_list:
        pkt.time = base_time + clock * 0.01
        clock += 1
        packets.append(pkt)
        total_bytes += len(pkt)

        if first_time is None:
            first_time = float(pkt.time)
        last_time = float(pkt.time)

    flows.append({
        "flow_id": flow_id,
        "scenario": scenario,
        "label": label,
        "src_ip": src,
        "dst_ip": dst,
        "protocol": proto,
        "src_port": sport,
        "dst_port": dport,
        "packet_count": len(packet_list),
        "total_bytes": total_bytes,
        "duration_ms": round((last_time-first_time)*1000, 3)
    })

# Benign TCP sessions
for i in range(10):
    src, dst = "198.18.0.10", "198.18.0.20"
    sport, dport = 40000+i, 443

    p = [
        Ether()/IP(src=src,dst=dst)/
        TCP(sport=sport,dport=dport,flags="S",seq=1000+i),

        Ether()/IP(src=dst,dst=src)/
        TCP(sport=dport,dport=sport,flags="SA",seq=2000+i,ack=1001+i),

        Ether()/IP(src=src,dst=dst)/
        TCP(sport=sport,dport=dport,flags="A",seq=1001+i,ack=2001+i),

        Ether()/IP(src=src,dst=dst)/
        TCP(sport=sport,dport=dport,flags="PA")/
        Raw(b"GET /lab HTTP/1.1\r\nHost: research.invalid\r\n\r\n"),

        Ether()/IP(src=dst,dst=src)/
        TCP(sport=dport,dport=sport,flags="PA")/
        Raw(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK"),

        Ether()/IP(src=src,dst=dst)/
        TCP(sport=sport,dport=dport,flags="FA")
    ]

    save_flow(f"benign_tcp_{i+1:02}", "BENIGN_WEB",
              "BENIGN", src, dst, "TCP", sport, dport, p)

# Controlled TCP port-scan simulation: no packets are transmitted
for i, port in enumerate(range(20, 44)):
    src, dst, sport = "198.18.0.30", "198.18.0.20", 51000+i
    pkt = Ether()/IP(src=src,dst=dst)/TCP(
        sport=sport, dport=port, flags="S", seq=3000+i
    )

    save_flow(f"scan_probe_{port}", "PORT_SCAN",
              "ATTACK_PORT_SCAN", src, dst, "TCP",
              sport, port, [pkt])

# Benign DNS queries
for i in range(8):
    src, dst, sport = "198.18.0.11", "198.18.0.53", 53000+i
    pkt = (
        Ether()/IP(src=src,dst=dst)/
        UDP(sport=sport,dport=53)/
        DNS(rd=1,qd=DNSQR(qname=f"node{i}.lab.invalid"))
    )
    save_flow(f"dns_query_{i+1:02}", "BENIGN_DNS",
              "BENIGN", src, dst, "UDP", sport, 53, [pkt])

# Controlled UDP burst scenario
src, dst, sport, dport = "198.18.0.40", "198.18.0.60", 55000, 9999
burst = [
    Ether()/IP(src=src,dst=dst)/
    UDP(sport=sport,dport=dport)/
    Raw(b"SIMULATED-LAB-BURST")
    for _ in range(32)
]
save_flow("udp_burst_01", "UDP_BURST",
          "ATTACK_UDP_BURST", src, dst, "UDP",
          sport, dport, burst)

wrpcap(str(pcap_path), packets)

# Read-back verification
readback = rdpcap(str(pcap_path))
assert len(readback) == len(packets), "PCAP read-back mismatch"

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(flows[0].keys()))
    writer.writeheader()
    writer.writerows(flows)

summary = {
    "pcap": str(pcap_path),
    "ground_truth_csv": str(csv_path),
    "packet_count": len(packets),
    "flow_count": len(flows),
    "labels": dict(Counter(x["label"] for x in flows)),
    "offline_only": True,
    "packets_transmitted": False,
    "note": "Controlled toy simulation; not CIC data and not a paper result."
}

(out / "simulation_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)

print(json.dumps(summary, indent=2), flush=True)
