from pathlib import Path
import urllib.request

DATA_URL = "https://huggingface.co/datasets/threatcluster/ransomware-leak-site-victims/resolve/main/data.jsonl"
DEST = Path("data.jsonl")

def main():
    if DEST.exists() and DEST.stat().st_size > 0:
        print(f"Dataset sudah tersedia: {DEST} ({DEST.stat().st_size:,} bytes)")
        return
    request = urllib.request.Request(DATA_URL, headers={"User-Agent": "RansomwareListingML/1.0"})
    print("Mengunduh snapshot dataset dari Hugging Face...")
    with urllib.request.urlopen(request, timeout=120) as response, DEST.open("wb") as output:
        output.write(response.read())
    print(f"Selesai: {DEST} ({DEST.stat().st_size:,} bytes)")

if __name__ == "__main__":
    main()
