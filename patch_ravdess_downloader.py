from pathlib import Path

p = Path("src/models/train_ravdess_external_cnns.py")
s = p.read_text(encoding="utf-8-sig")

start = s.index("def download(")
end = s.index("\ndef extract(", start)

replacement = r'''
def download(url, path):
    import os
    import subprocess
    import zipfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists() and path.stat().st_size > 10_000_000:
        if zipfile.is_zipfile(path):
            print("Already downloaded:", path.name)
            return

    tmp = path.with_suffix(path.suffix + ".part")

    urls = [url]
    if path.name.startswith("Audio_Speech_Actors"):
        urls = [
            "https://zenodo.org/api/records/11063852/files/Audio_Speech_Actors_01-24_16k.zip/content",
            "https://zenodo.org/records/11063852/files/Audio_Speech_Actors_01-24_16k.zip?download=1",
            "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1",
        ]

    errors = []
    for candidate in urls:
        try:
            if tmp.exists():
                tmp.unlink()

            print("\\nTrying download:", candidate, flush=True)

            result = subprocess.run([
                "curl.exe", "-fL",
                "--retry", "3",
                "--retry-all-errors",
                "--connect-timeout", "30",
                "--max-time", "1800",
                "-A", "Mozilla/5.0",
                "-o", str(tmp),
                candidate
            ], check=False)

            if result.returncode != 0:
                raise RuntimeError("curl exit code: " + str(result.returncode))

            if not tmp.exists() or tmp.stat().st_size < 1_000_000:
                raise RuntimeError("Downloaded file is too small.")

            if not zipfile.is_zipfile(tmp):
                raise RuntimeError("Downloaded file is not a valid ZIP.")

            os.replace(tmp, path)
            print("\\nVerified download:", path, flush=True)
            return

        except Exception as e:
            errors.append(candidate + " -> " + str(e))
            print("Download source failed:", str(e), flush=True)

    if tmp.exists():
        tmp.unlink()

    raise RuntimeError("All download sources failed:\\n" + "\\n".join(errors))

'''

s = s[:start] + replacement + s[end:]
p.write_text(s, encoding="utf-8")
print("Downloader successfully replaced.")
