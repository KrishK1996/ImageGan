"""
Download one genre of WikiArt and save it as small square images.

Source: https://huggingface.co/datasets/davanstrien/wikiart-resized (about 5 GB
in 11 files). Each file is deleted after use, so disk use stays low.

    python prepare_data.py --genre landscape --image-size 64 --out data/landscapes
"""

import argparse
import io
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

REPO = 'davanstrien/wikiart-resized'
GENRES = ['abstract_painting', 'cityscape', 'genre_painting', 'illustration', 'landscape',
          'nude_painting', 'portrait', 'religious_painting', 'sketch_and_study',
          'still_life', 'Unknown Genre']


def to_square(data, size):
    """Decode image bytes, then centre-crop and resize to size x size"""
    image = Image.open(io.BytesIO(data)).convert('RGB')
    return ImageOps.fit(image, (size, size), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--genre', choices=GENRES, default='landscape')
    parser.add_argument('--image-size', type=int, default=64)
    parser.add_argument('--out', type=Path, default=Path('data/landscapes'))
    parser.add_argument('--max-shards', type=int, default=0, help='0 = all files')
    args = parser.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    args.out.mkdir(parents=True, exist_ok=True)
    genre_id = GENRES.index(args.genre)
    shards = sorted(f for f in HfApi().list_repo_files(REPO, repo_type='dataset')
                    if f.endswith('.parquet'))
    if args.max_shards:
        shards = shards[:args.max_shards]

    saved = skipped = 0
    for shard_no, name in enumerate(shards):
        with tempfile.TemporaryDirectory() as tmp:
            table = pq.ParquetFile(hf_hub_download(REPO, name, repo_type='dataset', local_dir=tmp))
            row = 0
            for batch in table.iter_batches(batch_size=256, columns=['image', 'genre']):
                for item in batch.to_pylist():
                    row += 1
                    if item['genre'] != genre_id:
                        continue
                    if not item['image'] or not item['image']['bytes']:
                        skipped += 1  # a few rows have no picture
                        continue
                    try:
                        image = to_square(item['image']['bytes'], args.image_size)
                    except OSError:
                        skipped += 1
                        continue
                    image.save(args.out / f'{shard_no:02d}_{row:05d}.png')
                    saved += 1
            table.close()
        print(f'{shard_no + 1}/{len(shards)} files done, {saved} images saved', flush=True)
    print(f'Finished: {saved} {args.genre} images in {args.out} ({skipped} missing or unreadable)')


if __name__ == '__main__':
    main()
