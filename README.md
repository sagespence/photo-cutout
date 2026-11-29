# photo-cutout

One product photo in, website-ready pictures out. It cuts the subject out with Apple's
Vision framework, trims it, adds a soft coloured glow and a contact shadow, and writes
WebP files plus an HTML block you can paste into a page.

It started as a tool for a small shop's product pages, where each new piece arrived as a
phone photo and had to go on the site looking like the rest.

![Coffee mug: original photo, cutout, finished picture](examples/mug.jpg)
![Teapot: original photo, cutout, finished picture](examples/teapot.jpg)
![Cat: original photo, cutout, finished picture](examples/cat.jpg)
![Glass jar: original photo, cutout, finished picture](examples/candle.jpg)

Left to right: the photo as it came in, the see-through cutout, the finished picture.
MIT applies to the code only. The example pictures keep their photos' licences, listed in
[CREDITS.md](CREDITS.md).

## What it does

1. Cuts the subject out of its background. It runs Apple Vision once on the whole photo,
   then again on a crop around the subject, which can bring back small details (handles,
   thin parts) the first pass lost, then pulls the edge in by about one pixel per 800 pixels of photo size to drop
   the background-coloured rim.
2. Trims the picture to the subject with a small clear margin.
3. Picks a glow colour from the subject's strongest colour. A piece with almost no strong
   colour (under 2% of its pixels) gets a neutral silver glow instead of an invented one.
4. Paints the glow and a contact shadow behind the subject.
5. Saves a see-through WebP and a finished preview WebP, at most 1000 pixels on the long
   side, aiming for about 120 KB each. A busy picture can go over, and the script says so.
6. Prints and saves an HTML block for the item.

It stops with a plain message instead of writing a bad picture when the cut finds almost
nothing, grabs most of the frame, or comes out too small to use.

## Requirements

- macOS 14 or later. The cutout uses Apple's Vision framework, so it does not run on
  Windows or Linux.
- Xcode command line tools, for `swiftc` (`xcode-select --install`). The Vision helper in
  `mask.swift` is compiled to `./mask` the first time the script runs.
- Python 3.9 or later.

```bash
git clone https://github.com/sagespence/photo-cutout.git
cd photo-cutout
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested on macOS 15.7 with Python 3.15, OpenCV 5.1, Pillow 13 and NumPy 2.5. OpenCV 5.1
only ships for macOS 15, so on macOS 14 pip installs OpenCV 4.x instead. That setup has not
been tested.

## Usage

```bash
python3 cutout.py photo.jpg
```

Any JPEG or PNG works. An iPhone HEIC photo has to be exported as JPEG first.

```bash
python3 cutout.py photo.jpg --name "Blue Mug" --size "350 ml" --tag one-of-one --out output
```

| Option | What it does | Default |
|---|---|---|
| `--name` | Item name, used for the file names and the HTML | the photo's file name, without the extension |
| `--size` | Size line in the HTML | `Size to be confirmed` |
| `--tag` | `one-of-one` or `available` | `available` |
| `--screenshot` | The photo is a phone screenshot: crop the app bars off first | off |
| `--out` | Folder for the finished files | `output` |

For a photo named `blue-mug.jpg` it writes:

- `blue-mug.webp`, the see-through cutout
- `blue-mug-preview.webp`, the finished picture on a dark background
- `blue-mug.html`, the HTML block, with the stylesheet rules to add once

The HTML points at `images/blue-mug.webp`, so copy that file into an `images` folder next to
the page and paste the `<article>` block in. The preview file is only for looking at. Each
run overwrites files of the same name in the output folder.

## Known limits

- Mac only, because of Apple Vision.
- Gaps inside a subject can be filled in. In testing, a bicycle's wheels came out with the
  wall behind them still showing between the spokes.
- A photo with no single clear subject (a close-up inside a plant, say) falls back to a
  best guess based on where the eye goes, and prints a warning. Check those by hand.
- Screenshot cropping is off unless you pass `--screenshot`, because on ordinary photos
  it could trim rows that belonged to the picture.

## Licence

The code is MIT licensed (see [LICENSE](LICENSE)). The example photos keep their own
licences, listed in [CREDITS.md](CREDITS.md).
