# Utility for downloading datasets
import os
import requests

def download_dataset(url, dest_folder):
	os.makedirs(dest_folder, exist_ok=True)
	filename = url.split('/')[-1].split('?')[0]
	dest_path = os.path.join(dest_folder, filename)
	if os.path.exists(os.path.join(dest_folder, '1.png')):
		os.remove(os.path.join(dest_folder, '1.png'))
	if not os.path.exists(dest_path):
		print(f"Téléchargement {filename}...")
		r = requests.get(url, stream=True)
		with open(dest_path, 'wb') as f:
			for chunk in r.iter_content(chunk_size=8192):
				f.write(chunk)
	else:
		print(f"{filename} déjà téléchargé.")
	return dest_path
