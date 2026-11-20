# CIC-IDS-2017 Dataset Preflight

Total records: 2,830,743
CSV files: 8
Header columns: 79
Features after duplicate removal: 77
Schema mismatches: []

## Combined labels
- 'BENIGN': 2,273,097
- 'DoS Hulk': 231,073
- 'PortScan': 158,930
- 'DDoS': 128,027
- 'DoS GoldenEye': 10,293
- 'FTP-Patator': 7,938
- 'SSH-Patator': 5,897
- 'DoS slowloris': 5,796
- 'DoS Slowhttptest': 5,499
- 'Bot': 1,966
- 'Web Attack � Brute Force': 1,507
- 'Web Attack � XSS': 652
- 'Infiltration': 36
- 'Web Attack � Sql Injection': 21
- 'Heartbleed': 11

## Feature anomalies
- Flow Bytes/s [column 14]: {"finite": 2827876, "blank": 0, "nonnumeric": 0, "nan": 1358, "positive_infinity": 1509, "negative_infinity": 0, "minimum": -261000000.0, "maximum": 2071000000.0}
- Flow Packets/s [column 15]: {"finite": 2827876, "blank": 0, "nonnumeric": 0, "nan": 0, "positive_infinity": 2867, "negative_infinity": 0, "minimum": -2000000.0, "maximum": 4000000.0}

Original source CSV files were not modified.
This report is a data-quality audit, not a model result.