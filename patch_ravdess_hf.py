from pathlib import Path

p = Path("src/models/train_ravdess_external_cnns.py")
s = p.read_text(encoding="utf-8-sig")

s = s.replace(
'"https://zenodo.org/api/records/11063852/files/Audio_Speech_Actors_01-24_16k.zip/content",',
'"https://huggingface.co/Dongchao/detect_dataset/resolve/main/Audio_Speech_Actors_01-24.zip",'
)

p.write_text(s, encoding="utf-8")
print("Hugging Face audio mirror configured.")
