# shero

![A row of galloping horses made of red light, reflected in a black floor](docs/row.jpg)

In 1878 Eadweard Muybridge photographed a galloping horse with a row of cameras. All twelve pictures on his plate are in one 4096 x 4096 phase mask here. Shine a laser through it and hold a screen 40 mm away, and the horse is standing still. Move the screen back 12 mm at a time and it gallops. The mask never changes.

shero is the CUDA program that solves for that mask. You give it pictures and distances, and it adjusts 16 million phase values until diffraction draws every picture in its place.

It is a simulation. I have not made the glass yet.

![The horse on a screen, as the screen moves through the eleven galloping pictures](docs/gallop.gif)

## Try it

Windows, CUDA 13, Visual Studio 2022 build tools.

```
pwsh build.ps1
python tools/art.py --name cintu
build\shero solve out/trio.holo art/saturn.png@20 art/butterfly.png@40 art/name.png@60 --n 2048
build\shero show out/trio.holo
```

That mask has Saturn at 20 mm, a butterfly at 40 mm and a name at 60 mm. Three pictures at 2048 take about 4 seconds for 300 steps on an RTX 5060 laptop.

In the window, drag the slider or press 1, 2, 3. Space plays it back and forth. `shero live` takes the same arguments as `solve` and shows the pictures forming.

Masks can be 512, 1024, 2048 or 4096 pixels square, and any png or jpg works as a target. White on black works best, since the light for a bright background has to come from somewhere. `--wide` solves for a 16:9 picture and lets stray light land above and below it.

## The horse

```
python tools/horse.py plate.jpg
build\shero solve out/horse.holo art/horse/00.png@40 art/horse/01.png@52 art/horse/02.png@64 art/horse/03.png@76 art/horse/04.png@88 art/horse/05.png@100 art/horse/06.png@112 art/horse/07.png@124 art/horse/08.png@136 art/horse/09.png@148 art/horse/10.png@160 art/horse/11.png@172 --n 4096 --wide --lambda 638 --light 9 --iters 700
python tools/launch.py out/launch.mp4
```

`plate.jpg` is the [5694 x 3510 scan on Wikimedia Commons](https://commons.wikimedia.org/wiki/File:The_Horse_in_Motion_high_res.jpg), in the public domain. `horse.py` cuts the silhouettes out and makes them bright on black. The last photograph on the plate, the standing horse, goes first.

Twelve pictures in one mask come out between 16.6 and 18.3 dB PSNR. The ghosts around the legs are the other eleven.

`shero fly` is the camera for that film. It puts a faint screen at every solved distance and thin fog between them, both lit by the propagated field, and lets you look from the side. The black floor, the fog and the film grain are staging. In a clear room you would only see a picture where you put a screen.

The Python tools need numpy, scipy and Pillow, and the films need ffmpeg with NVENC. `tools/doc.py` and `tools/movie.py` render the other films, from masks of art drawn by `tools/evidence.py` and `tools/scenes.py`.

In one of them the mask is broken. With 53% of the glass left, the eye at 130 mm is still clear. With 9% you can make out the whole eye, but it is rough.

## Printing one

The masks above need etched glass. `tools/card.py` makes a simpler hologram that a laser printer can put on clear film.

```
python tools/scenes.py
python tools/evidence.py
python tools/card.py out/card.pdf --test out/card_test.png
python tools/card.py out/mine.pdf --name hello --pictures a.png b.png c.png
```

The page looks like grey noise. Put a laser pointer through a patch, aim at a wall 3 m away in a dark room, and a picture about 35 mm wide should appear next to the bright spot. Slide the film along strip C and the butterfly flaps. Print it at 100% scale and 1200 dpi, black only. The pointer should have a focus ring, so you can make its spot small on the wall.

This is a separate small solver in numpy, because printed dots can only block light and the wall is far away. It doesn't use the CUDA engine, and each patch holds one picture at any distance. An upside-down copy always appears on the other side of the spot.

I have only tested it in simulation so far. `--test` reads the finished page, adds spread toner, pinholes and grey blacks, and draws what the wall should show. With the poor printer settings the picture gets about 2% of the light, against 5% from a perfect print, and is still readable.

## Memory

A 4096 x 4096 complex field is 128 MiB. An autograd-style solver keeps one per picture, so 64 pictures need 8.7 GiB and my card has 8. shero uses 380 MiB for 4 pictures and 380 MiB for 64.

All planes share the first forward transform, and their gradients are summed in frequency space before one last inverse. That makes 2K + 2 transforms for K planes, where the simple version does 4K. One working field is reused by every plane. Targets stay in host memory and stream through a three-slot ring.

## Speed

Milliseconds per step (gradient and Adam update) with 4096 x 4096 fields, RTX 5060 laptop at 70 W, median of repeated steps:

| pictures | cuFFT, 4K transforms | cuFFT, 2K + 2 | cuFFT, 2K + 2, empty rows skipped | shero |
|---:|---:|---:|---:|---:|
| 1 | 20.8 | 19.1 | 15.3 | 4.2 |
| 4 | 78.3 | 52.3 | 42.8 | 14.8 |
| 16 | 305 | 184 | 153 | 58.3 |
| 64 | does not fit | 729 | 609 | 230 |

I wrote the cuFFT versions too. The third is the fair one to compare with, and shero is about 2.6 times faster than it at 16 and 64 pictures.

The gain comes from writing the FFT myself, in `src/fft.h`. Each thread ends a transform holding the same indices it started with, so one kernel can run an inverse FFT, compute the loss and run the forward FFT without going back to memory. A second kernel finishes one plane and starts the next. Each plane costs two trips through memory.

`shero bench` reruns the table. Plug the laptop in first. On battery the driver capped mine at 20 W and every number got about four times worse.

## Is it right?

`shero verify` compares the gradient with a float64 cuFFT version that shares no code with the engine, and checks that version against finite differences. The gradient error is between 3e-7 and 6e-7 for fields up to 4096, and 1.8e-6 at 8192. `tools/check.py` propagates a finished mask again in numpy, and the intensities agree to 5e-7, including at distances the solver never saw.

The propagation phase was the hard part in float32. Written the textbook way it is around 100,000 turns, which leaves float32 a resolution of about 0.01 of a turn. `transfer` in `src/fused.cu` drops the constant part and carries the large terms as pairs of floats.

nvcc 13.3 with MSVC also cost me a while. It drops the statement after an unbraced `if constexpr (false) for (...)`, with no warning. The braces in `fft.h` are there for that.

## Limits

- Pictures interfere with each other. Three give 20 to 23 dB PSNR, and eight poses of a flapping butterfly give 15 to 20 dB. You can see speckle and some ghosting around Saturn.
- `--light 20` asks every picture to use 20% of the light, and sparse ones miss it: the name gets 15%. Without that limit the solver scored 26 dB on the name while sending it 0.2% of the light.
- Each picture gets its own exposure, both in the viewer and in the films.
- The model is a flat, perfectly made mask lit by one wavelength. `--levels 8` solves for eight etch depths and loses 2 to 3 dB. `shero export` writes the depth map in nanometres for fused silica, but I have not tested it with a fab.

The method follows the gradient-based holography work from Stanford's Computational Imaging Lab. The band limit is from Matsushima and Shimobaba, Optics Express 17, 19662 (2009).
