# shero

![a row of galloping horses made of red light, reflected in a black floor](docs/row.jpg)

in 1878 eadweard muybridge photographed a galloping horse with a row of cameras. all twelve pictures on his plate are in one 4096 x 4096 phase mask here. shine a laser through it and hold a screen 40 mm away, and the horse is standing still. move the screen back 12 mm at a time and it gallops. the mask never changes.

shero is the cuda program that solves for that mask. you give it pictures and distances, and it adjusts 16 million phase values until diffraction draws every picture in its place.

it is a simulation. i have not made the glass yet.

i wrote about [how it works and what went wrong](https://cintu07.github.io/posts/shero/).

![the horse on a screen, as the screen moves through the eleven galloping pictures](docs/gallop.gif)

## try it in the browser

[cintu07.github.io/shero](https://cintu07.github.io/shero/) solves your own words and pictures on your own graphics card. it's a smaller version of the solver in webgpu, in `docs/`, and it needs no install. your pictures stay on your device.

the glass is 1024 squares wide there, or 2048 if you pick it. seven pictures at 1024 took 3.2 s on my rtx 5060 laptop, with the page redrawing while it solved. the intel graphics in the same laptop was too slow for that, so the page dropped to 512 by itself and took 18 s. without webgpu it runs on the processor at 256.

`python -m http.server -d docs` runs it locally. the page can save the glass as a file that `shero show` opens, and `tools/check.py` agrees with those files to 5e-7.

## build it

windows, cuda 13, visual studio 2022 build tools.

```
pwsh build.ps1
python tools/art.py --name cintu
build\shero solve out/trio.holo art/saturn.png@20 art/butterfly.png@40 art/name.png@60 --n 2048
build\shero show out/trio.holo
```

that mask has saturn at 20 mm, a butterfly at 40 mm and a name at 60 mm. three pictures at 2048 take about 4 seconds for 300 steps on an rtx 5060 laptop.

in the window, drag the slider or press 1, 2, 3. space plays it back and forth. `shero live` takes the same arguments as `solve` and shows the pictures forming.

masks can be 512, 1024, 2048 or 4096 pixels square, and any png or jpg works as a target. white on black works best, since the light for a bright background has to come from somewhere. `--wide` solves for a 16:9 picture and lets stray light land above and below it.

## the horse

```
python tools/horse.py plate.jpg
build\shero solve out/horse.holo art/horse/00.png@40 art/horse/01.png@52 art/horse/02.png@64 art/horse/03.png@76 art/horse/04.png@88 art/horse/05.png@100 art/horse/06.png@112 art/horse/07.png@124 art/horse/08.png@136 art/horse/09.png@148 art/horse/10.png@160 art/horse/11.png@172 --n 4096 --wide --lambda 638 --light 9 --iters 700
python tools/launch.py out/launch.mp4
```

`plate.jpg` is the [5694 x 3510 scan on wikimedia commons](https://commons.wikimedia.org/wiki/File:The_Horse_in_Motion_high_res.jpg), in the public domain. `horse.py` cuts the silhouettes out and makes them bright on black. the last photograph on the plate, the standing horse, goes first.

twelve pictures in one mask come out between 16.6 and 18.3 db psnr. the ghosts around the legs are the other eleven.

`shero fly` is the camera for that film. it puts a faint screen at every solved distance and thin fog between them, both lit by the propagated field, and lets you look from the side. the black floor, the fog and the film grain are staging. in a clear room you would only see a picture where you put a screen.

the python tools need numpy, scipy and pillow, and the films need ffmpeg with nvenc. `tools/doc.py` and `tools/movie.py` render the other films, from masks of art drawn by `tools/evidence.py` and `tools/scenes.py`.

in one of them the mask is broken. with 53% of the glass left, the eye at 130 mm is still clear. with 9% you can make out the whole eye, but it is rough.

## more films

`tools/scenery.py` draws the pictures for seven more masks and `tools/reels.py` films them. the top of `scenery.py` says where the moon maps and the wave print come from, both public domain. the smoke is simulated with torch on the cpu.

```
python tools/scenery.py moon moon_color.tif moon_dem.tif
python tools/scenery.py wave wave.jpg
python tools/scenery.py forest
python tools/scenery.py smoke
python tools/scenery.py gates
python tools/scenery.py cathedral
python tools/scenery.py city
build\shero solve out/moon.holo art/moon/00.png@40 art/moon/01.png@62 art/moon/02.png@84 art/moon/03.png@106 art/moon/04.png@128 art/moon/05.png@150 art/moon/06.png@172 --n 4096 --wide --lambda 638 --light 8 --iters 400
build\shero solve out/forest.holo art/forest/00.png@34 art/forest/01.png@47 art/forest/02.png@60 art/forest/03.png@73 art/forest/04.png@86 art/forest/05.png@99 art/forest/06.png@112 art/forest/07.png@125 --n 4096 --wide --lambda 638 --light 3.5 --iters 300
build\shero solve out/smoke.holo art/smoke/00.png@40 art/smoke/01.png@41.5 art/smoke/02.png@43 art/smoke/03.png@44.5 art/smoke/04.png@46 art/smoke/05.png@47.5 art/smoke/06.png@49 art/smoke/07.png@50.5 art/smoke/08.png@52 art/smoke/09.png@53.5 art/smoke/10.png@55 art/smoke/11.png@56.5 art/smoke/12.png@58 art/smoke/13.png@59.5 art/smoke/14.png@61 art/smoke/15.png@62.5 art/smoke/16.png@64 art/smoke/17.png@65.5 art/smoke/18.png@67 art/smoke/19.png@68.5 art/smoke/20.png@70 art/smoke/21.png@71.5 art/smoke/22.png@73 art/smoke/23.png@74.5 --n 4096 --wide --lambda 638 --light 9 --iters 220
build\shero solve out/gates.holo art/gates/00.png@30 art/gates/01.png@40 art/gates/02.png@50 art/gates/03.png@60 art/gates/04.png@70 art/gates/05.png@80*1.2 art/gates/06.png@90*1.5 art/gates/07.png@100*1.8 art/gates/08.png@110*2.2 art/gates/09.png@120*2.6 art/gates/10.png@160*2.5 --n 4096 --wide --lambda 638 --light 3 --iters 400
build\shero solve out/cathedral.holo art/cathedral/00.png@30 art/cathedral/01.png@40 art/cathedral/02.png@50 art/cathedral/03.png@60 art/cathedral/04.png@70 art/cathedral/05.png@80*1.2 art/cathedral/06.png@90*1.5 art/cathedral/07.png@100*1.8 art/cathedral/08.png@110*2.2 art/cathedral/09.png@120*2.6 art/cathedral/10.png@160*2.5 --n 4096 --wide --lambda 638 --light 3 --iters 400
build\shero solve out/city.holo art/city/00.png@30 art/city/01.png@40 art/city/02.png@50 art/city/03.png@60 art/city/04.png@70*1.2 art/city/05.png@80*1.5 art/city/06.png@90*2.5 art/city/07.png@100*3 art/city/08.png@110*2 art/city/09.png@120*2 art/city/10.png@150*2 --n 4096 --wide --lambda 638 --light 3 --iters 400
python tools/reels.py gates out/gates.mp4
```

the other names are `cathedral`, `city`, `forest`, `moon`, `smoke` and `wave`. `gates` uses the pictures of `moon`. `wave` does its own solve with `shero learn`, which writes every step as a frame, so the film starts at random glass.

`*2.5` after a distance makes that picture count 2.5 times as much. without it the solver left the moon behind the gates black, because the other ten pictures were worth more to it. the last distance matters as well. at 638 nm the mask bends light by 9 degrees at most, so a picture right behind another one can only be lit through it. in the moon film, 13 phases tore each other's edges and 7 of them 22 mm apart did not.

## printing one

the masks above need etched glass. `tools/card.py` makes a simpler hologram that a laser printer can put on clear film.

```
python tools/scenes.py
python tools/evidence.py
python tools/card.py out/card.pdf --test out/card_test.png
python tools/card.py out/mine.pdf --name hello --pictures a.png b.png c.png
```

the page looks like grey noise. put a laser pointer through a patch, aim at a wall 3 m away in a dark room, and a picture about 35 mm wide should appear next to the bright spot. slide the film along strip c and the butterfly flaps. print it at 100% scale and 1200 dpi, black only. the pointer should have a focus ring, so you can make its spot small on the wall.

this is a separate small solver in numpy, because printed dots can only block light and the wall is far away. it doesn't use the cuda engine, and each patch holds one picture at any distance. an upside-down copy always appears on the other side of the spot.

i have only tested it in simulation so far. `--test` reads the finished page, adds spread toner, pinholes and grey blacks, and draws what the wall should show. with the poor printer settings the picture gets about 2% of the light, against 5% from a perfect print, and is still readable.

## memory

a 4096 x 4096 complex field is 128 mib. an autograd-style solver keeps one per picture, so 64 pictures need 8.7 gib and my card has 8. shero uses 380 mib for 4 pictures and 380 mib for 64.

all planes share the first forward transform, and their gradients are summed in frequency space before one last inverse. that makes 2 transforms per picture plus 2 more, where the simple version does 4 per picture. one working field is reused by every plane. targets stay in host memory and stream through a three-slot ring.

## speed

milliseconds per step (gradient and adam update) with 4096 x 4096 fields, rtx 5060 laptop at 70 w, median of repeated steps:

| pictures | cufft, 4 transforms per picture | cufft, 2 per picture | cufft, 2 per picture, empty rows skipped | shero |
|---:|---:|---:|---:|---:|
| 1 | 20.8 | 19.1 | 15.3 | 4.2 |
| 4 | 78.3 | 52.3 | 42.8 | 14.8 |
| 16 | 305 | 184 | 153 | 58.3 |
| 64 | does not fit | 729 | 609 | 230 |

i wrote the cufft versions too. the third is the fair one to compare with, and shero is about 2.6 times faster than it at 16 and 64 pictures.

the gain comes from writing the fft myself, in `src/fft.h`. each thread ends a transform holding the same indices it started with, so one kernel can run an inverse fft, compute the loss and run the forward fft without going back to memory. a second kernel finishes one plane and starts the next. each plane costs two trips through memory.

`shero bench` reruns the table. plug the laptop in first. on battery the driver capped mine at 20 w and every number got about four times worse.

## is it right?

`shero verify` compares the gradient with a float64 cufft version that shares no code with the engine, and checks that version against finite differences. the gradient error is between 3e-7 and 6e-7 for fields up to 4096, and 1.8e-6 at 8192. `tools/check.py` propagates a finished mask again in numpy, and the intensities agree to 5e-7, including at distances the solver never saw.

the propagation phase was the hard part in float32. written the textbook way it is around 100,000 turns, which leaves float32 a resolution of about 0.01 of a turn. `transfer` in `src/fused.cu` drops the constant part and carries the large terms as pairs of floats.

nvcc 13.3 with msvc also cost me a while. it drops the statement after an unbraced `if constexpr (false) for (...)`, with no warning. the braces in `fft.h` are there for that.

## limits

- pictures interfere with each other. three give 20 to 23 db psnr, and eight poses of a flapping butterfly give 15 to 20 db. you can see speckle and some ghosting around saturn.
- `--light 20` asks every picture to use 20% of the light, and sparse ones miss it: the name gets 15%. with the limit off (`--light 0.001`) the name scores 25.4 db and not 22.2, and gets 1.5% of the light.
- each picture gets its own exposure, both in the viewer and in the films.
- the model is a flat, perfectly made mask lit by one wavelength. `--levels 8` solves for eight etch depths and loses 2 to 3 db. `shero export` writes the depth map in nanometres for fused silica, but i have not tested it with a fab.

the method follows the gradient-based holography work from stanford's computational imaging lab. the band limit is from matsushima and shimobaba, optics express 17, 19662 (2009).
