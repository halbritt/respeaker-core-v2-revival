# Assembly guide

How to build the [enclosure](README.md) from the printed parts, the board and the driver.

Status: one case has been built (2026-11-30) with the printed TPU gaskets and the board on the
screw posts. In-room frequency response, amplifier clipping and microphone coupling have been
measured ([README](README.md#measured)); the gasket seal was not pressure-tested. One
change was needed: the lead hole in the deck was too small for the plug (see step 3). The
pictures come from the CAD model, not from the finished unit, and the board and the driver in
them are plain stand-ins.

![The finished case](assembly/overview.png)

The case is a stack of three printed parts. The base goes on from below, the deck from above,
and the board sits on top of the deck.

![The case cut through the middle, seen from the south](assembly/section.png)

## What you need

![Every part, pulled apart along the centre line](assembly/exploded.png)

Printed parts: `base`, `body` and `deck`, the two TPU gaskets if you use them, and the top
`cover` if you want one. See [Printing](README.md#printing).

Bought parts:

![The fasteners, to one scale](assembly/fasteners.png)

| Count | Part | Used in step |
|---|---|---|
| 16 | M3 heat-set insert, 5 mm outside diameter, 4 mm long | 1 |
| 4 | M3 x 6 screw with washer | 2 |
| 6 | M3 x 8 screw | 4 |
| 6 | M3 x 14 screw | 5 |
| 4 | M3 x 8 screw and 4 soft washers, about 1 mm thick | 6 |
| 3 | stick-on foot, 10 mm | 5 |
| 1 | Dayton Audio ND65-4 driver | 2 |
| 1 | two-core lead, about 300 mm, with a JST PH 2.0 plug for the board | 2, 3, 6 |
| 2 | printed TPU gasket, one for the driver and one for the deck; or 1 mm foam tape or sealant | 2, 4 |
| | a little glue, polyester wadding | 3, 4 |
| 4 | M3 x 10 screw, in place of the four M3 x 8 in the board, if you fit the cover | 7 |
| | open-weave cloth, about 140 mm square, and contact adhesive, for the cover | 7 |

Tools:

- A soldering iron with a tip for M3 inserts. The iron must reach the baffle at the bottom of
  the chamber, which is 100 mm deep and 90 mm wide.
- A screwdriver for your screws with a shaft at least 110 mm long. A magnetic tip helps: the
  driver screws go in at the bottom of the chamber.
- Solder for the lead.

## Before you start

Both print projects start with a short plate: the deck and an 8 mm slice of the baffle. Print
that plate first and use it to check three things before you print the body and base.

1. Put the board in the deck. Every socket must line up with its opening.
2. Set an insert in the baffle slice. Use it to find the iron temperature and to practise.
3. Put the driver on the baffle slice. The four holes must line up with the insert holes.

This is how the deck faces. North is the edge of the board with the USB and Ethernet sockets.
The body and base are the same on all six sides, so only the deck and the board have a
direction.

![The deck from above, with its openings](assembly/deck-plan.png)

## Step 1: set the sixteen inserts

All inserts go into the body. Each hole is 4.0 mm wide. Set every insert flush with the face
around it.

Six go in the top of the corner columns:

![Six inserts in the top of the columns](assembly/step1-top.png)

Turn the body over. Six go in the foot of the columns:

![Six inserts in the foot of the columns](assembly/step1-foot.png)

Turn the body upright again. Four go in the baffle, from inside the chamber:

![Four inserts in the baffle, from inside the chamber](assembly/step1-baffle.png)

- Start with the iron near the print temperature of the plastic, and adjust on the test slice.
  Push gently and let the heat do the work.
- Keep the iron upright. A tilted insert gives a tilted screw.
- Stop at flush. The holes in the baffle are 5 mm deep and leave only 1 mm of plastic under
  them. An insert pushed too far breaks through to the outside.
- Press a flat piece of metal on each insert while it cools, to level it.
- Run a screw into each insert afterwards. Clear any plastic that came up inside the thread.

## Step 2: fit the driver

1. Solder the lead to the driver's terminals now, outside the case. Note which wire is on the
   positive terminal.
2. Lay the driver gasket on the baffle with its four holes over the inserts. If you use foam
   tape, put it round the opening and do not cover the insert holes.
3. Lower the driver into the chamber from the top, cone down, with the lead trailing up. Keep
   it level and do not turn it on the way down. The flange passes the columns with little room.
4. Set the four flange holes over the inserts. Fit the four M3 x 6 screws with their washers.
   Tighten them a little at a time, each one after the one opposite.

![The driver going down onto the baffle](assembly/step2-driver.png)

The cone and its surround come through the opening and stand 3.5 mm proud of the outside
face. From now on, do not stand the body on a surface that can touch the cone.

## Step 3: pass the lead through the deck

Pass the free end of the lead up through the 5 mm hole in the deck floor. Leave enough slack
inside the chamber for the deck to lift 50 mm clear of the body.

The JST PH plug does not go through the 5 mm hole. In the first build the hole was drilled out
until the plug passed, and then sealed with hot glue in step 4. Alternatively, pass the bare
ends of the lead down through the deck first, before you solder them in step 2. The deck then
hangs on the lead while you fit the driver, which is why the lead is 300 mm long.

## Step 4: close the chamber with the deck

1. Fill the chamber loosely with wadding. Keep it off the back of the cone.
2. Lay the deck gasket on the top face of the body with its six holes over the inserts. If you
   use foam tape, put it round the wall and the six columns and make holes for the screws.
3. Lower the deck onto the body. Pull the slack of the lead up through its hole as you go.
4. Fit the six M3 x 8 screws through the deck floor into the columns. Tighten them evenly,
   and only until the gasket is pressed down. The inserts hold in plastic.
5. Seal the lead hole with glue, from above. Hot glue works. Let it set.

![The deck going onto the body](assembly/step4-deck.png)

The west corner of the board carries the wifi aerial, 17 mm above one of these screws. If the
wifi range is poor, take that one screw out.

## Step 5: fit the base

1. Turn the case upside down. It stands on the rim of the deck.
2. Put the base on with its cone towards the driver and a pillar on each column.
3. Fit the six M3 x 14 screws. Their heads go 13 mm down into the pillars, so the screwdriver
   shaft must be thinner than 6 mm.
4. Press the three feet into the shallow recesses in the plate.
5. Turn the case upright.

![The base going on, with the case upside down](assembly/step5-base.png)

## Step 6: fit the board

1. Put a soft washer on each of the four posts.
2. Hold the board with its microphones up and the USB and Ethernet sockets to the north. Lower
   it straight down. The sockets drop into their openings.
3. Plug the lead into the board's speaker socket.
4. Fit the four M3 x 8 screws through the board into the posts. Each screw cuts its own thread
   in a 2.6 mm hole. Keep it upright, turn slowly and stop when the head touches the board.

![The board going onto its posts](assembly/step6-board.png)

Without washers, the top of the board is level with the rim of the deck. The washers lift it
by their own thickness, so use thin ones.

### With the TPU mounts

The [TPU variant](PCB-ISOLATION.md) uses a different deck and no screws in the board. Steps 1
to 5 are the same. In step 6, press the four mounts into the sockets in the deck, split foot
down, until each collar sits on its socket. Then press the board down beside each hole until
the split tip comes through and catches.

![The TPU mounts and the board](assembly/tpu-mounts.png)

## Step 7, if you want it: the top cover

The cover is an open grille over the board, held up on four legs that take the board's own
screws. Cloth stretched over it hides the board and lets the sound through. Its underside is
6 mm above the board and its skirt stops 2 mm above the rim of the deck, so it touches only
the board. It fits the screw-post deck only: the TPU mounts take the board's holes.

The grille is 2 mm thick with 1 mm ribs and is 77% open. The cells are 7.9 mm across, so it
does not change sound at speech frequencies. Each of the six microphones is under the middle
of a cell. Use a cloth that you can easily blow through when you hold it to your mouth, such
as speaker grille cloth or a thin knit. Felt and tight weaves take off the high frequencies.

![The cover going on over the board](assembly/cover.png)

1. Cover the grille before you fit it. Lay the cloth face down, put the cover on it grille
   down, and pull the cloth round the skirt. Glue it to the inside of the skirt, a little at
   a time, opposite sides in turn, so that it is tight and flat on the grille. Keep glue off
   the grille. Then cut a small cross in the cloth over each of the four legs, so that a screw
   and a screwdriver go through.
2. Remove the four M3 x 8 screws from the board.
3. Put the cover on the board, with its legs over the board's holes. It goes on one way only.
4. Fit an M3 x 10 down each leg, through the board and into the post. Tighten until the leg
   is firm on the board, no more: the screw holds in the plastic thread that the M3 x 8 cut.

![The cover in place, from above](assembly/cover-plan.png)

The cover is clamped to the board, so it can carry vibration from the case to the
microphones. If it buzzes when the speaker plays, fit a thin soft washer under each leg.

## When it is together

- Plug in each cable in turn. No plug may press on the deck.
- Push the cone in a little with two fingers and let go. In a sealed chamber it comes back
  slowly. If it springs back at once, look for a leak at the deck, the lead hole or the flange.
- Play a sound as the main README describes under [Speaker](../README.md#speaker). Listen for
  buzzing from the wadding, the lead or a loose screw.

## Making the pictures again

The pictures come from the model, so make them again after a change to `enclosure.py`:

    pip install build123d vtk pillow
    python3 assembly_guide.py assembly/

The script needs a graphics card or a software renderer that VTK can use without a screen.
