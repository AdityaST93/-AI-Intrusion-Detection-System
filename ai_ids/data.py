"""NSL-KDD loading, label mapping and download helpers."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BASE_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = {"train": "KDDTrain+.txt", "test": "KDDTest+.txt"}

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes", "land",
    "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
]
COLUMNS = FEATURES + ["label", "difficulty"]
CATEGORICAL = ["protocol_type", "service", "flag"]
CLASSES = ["normal", "dos", "probe", "r2l", "u2r"]

_FAMILIES = {
    "dos": "back land neptune pod smurf teardrop mailbomb apache2 processtable udpstorm worm",
    "probe": "satan ipsweep nmap portsweep mscan saint",
    "r2l": ("guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop "
            "snmpguess snmpgetattack httptunnel sendmail named"),
    "u2r": "buffer_overflow loadmodule rootkit perl sqlattack xterm ps",
}
ATTACK_MAP = {"normal": "normal"}
for _fam, _names in _FAMILIES.items():
    for _n in _names.split():
        ATTACK_MAP[_n] = _fam

DESCRIPTIONS = {
    "normal": "Legitimate traffic",
    "dos": "Denial of Service: floods a host/service until it is unavailable",
    "probe": "Reconnaissance: port/host scanning to map the network",
    "r2l": "Remote-to-Local: unauthorised remote access (e.g. password guessing)",
    "u2r": "User-to-Root: privilege escalation on a host the attacker already reached",
    "unknown_anomaly": "Never-seen-before behaviour flagged by the anomaly detector (possible zero-day)",
}
RESPONSE = {
    "dos": "Rate-limit / block the source, enable SYN cookies, check upstream scrubbing.",
    "probe": "Log source, block at the firewall, review exposed services.",
    "r2l": "Lock the targeted account, force credential reset, review auth logs.",
    "u2r": "Isolate the host, audit privileged processes, collect forensic image.",
    "unknown_anomaly": "Triage manually: capture PCAP in Wireshark and inspect the flow.",
}


def download(dest: Path = DATA_DIR) -> None:
    """Download NSL-KDD train/test files (public benchmark) into ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    for fname in FILES.values():
        target = dest / fname
        if target.exists():
            continue
        url = BASE_URL + fname.replace("+", "%2B")
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, target)


def load_nsl(path: str | Path) -> pd.DataFrame:
    """Load an NSL-KDD txt/csv file and add the 5-class ``family`` column."""
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df["family"] = df["label"].map(ATTACK_MAP)
    unknown = df.loc[df["family"].isna(), "label"].unique()
    if len(unknown):
        raise ValueError(f"Unmapped attack labels: {list(unknown)}")
    return df


def load_split(name: str) -> pd.DataFrame:
    path = DATA_DIR / FILES[name]
    if not path.exists():
        download()
    return load_nsl(path)


if __name__ == "__main__":
    download()
