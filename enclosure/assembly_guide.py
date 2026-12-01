#!/usr/bin/env python3
"""Pictures for ASSEMBLY.md, drawn from the same model as the printed parts.

    pip install build123d vtk pillow
    python3 assembly_guide.py [output directory]

Each picture is a shaded view of parts from enclosure.py, placed where the step needs them,
with labels and arrows drawn on top. The TPU picture reads the two meshes in out/ that
pcb-isolation.scad makes. Lengths are millimetres; positions are those of the finished stack,
base on z = 0, north (the USB and Ethernet edge) on +y.
"""
import math
import sys
from pathlib import Path

import vtk
from build123d import Box, Compound, Cylinder, GeomType, Pos
from OCP.BRep import BRep_Tool
from PIL import Image, ImageDraw, ImageFont
from vtk.util.numpy_support import vtk_to_numpy

import enclosure as E

HERE = Path(__file__).parent
LOW = E.LOW

IVORY = (0.93, 0.90, 0.80)
BRASS = (0.83, 0.63, 0.20)
STEEL = (0.70, 0.72, 0.76)
BOARD = (0.10, 0.40, 0.24)
DRIVER = (0.20, 0.20, 0.22)
FOAM = (0.36, 0.36, 0.40)
RUBBER = (0.13, 0.13, 0.13)
TPU = (0.95, 0.50, 0.10)
WIRE = (0.78, 0.12, 0.10)
INK = (30, 30, 34)
ARROW = (20, 90, 200)

Z_BODY = E.BASE_PLATE + E.THROAT          # underside of the body in the finished stack
Z_DECK = Z_BODY + E.BODY_H                # underside of the deck
Z_BOARD = Z_DECK + E.DECK_FLOOR + E.UNDER_BOARD
H = E.DRIVER_HOLES / 2
DRIVER_AT = [(x, y) for x in (-H, H) for y in (-H, H)]
SCALE = 2                                 # drawn this much larger, then reduced, for smooth edges


# ---- parts that enclosure.py does not model ---------------------------------------------

def tube(outside, inside, height):
    return Cylinder(outside / 2, height, align=LOW) - Cylinder(inside / 2, height, align=LOW)


def insert():
    """M3 heat-set insert, 5 mm outside, 4 mm long, standing on z = 0."""
    return tube(5.0, 2.5, 4.0)


def column_inserts(z):
    return Compound(children=E.ring(E.BOSS_AT, 6, Pos(0, 0, z) * insert()))


def baffle_inserts(z):
    return Compound(children=[Pos(x, y, z) * insert() for x, y in DRIVER_AT])


def driver_screws(z):
    """Four M3 x 6 screws with their washers; z is the top face of the flange."""
    found = []
    for x, y in DRIVER_AT:
        found += [Pos(x, y, z) * tube(7.0, 3.2, 0.5), Pos(x, y, z + 0.5) * E.screw(6)]
    return Compound(children=found)


def deck_screws(z):
    return Compound(children=E.ring(E.BOSS_AT, 6, Pos(0, 0, z) * E.screw(8)))


def base_screws(z):
    return Compound(children=E.ring(E.BOSS_AT, 6, Pos(0, 0, z) * E.screw(14, down=False)))


def board_screws(z):
    return Compound(children=[Pos(x, y, z) * E.screw(8) for x, y in E.BOARD_HOLES])


def soft_washers(z):
    return Compound(children=[Pos(x, y, z) * tube(6.4, 3.0, 1.0) for x, y in E.BOARD_HOLES])


def feet(z):
    return Compound(children=E.ring(30, 3, Pos(0, 0, z) * Cylinder(5, 2.5, align=LOW), start=30))


def opened(shape, y=-35.0):
    """`shape` with everything south of `y` cut away."""
    return shape - Pos(0, y - 150, -200) * Box(400, 300, 800, align=LOW)


# ---- drawing --------------------------------------------------------------------------------

def surface(shape):
    points, triangles = shape.tessellate(0.03, 0.15)
    pts = vtk.vtkPoints()
    for p in points:
        pts.InsertNextPoint(p.X, p.Y, p.Z)
    cells = vtk.vtkCellArray()
    for a, b, c in triangles:
        cells.InsertNextCell(3, (a, b, c))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    return poly


def outline(shape):
    """The edges of the model as lines, without the seams of round faces."""
    pts, cells = vtk.vtkPoints(), vtk.vtkCellArray()
    for face in shape.faces():
        for edge in face.edges():
            if BRep_Tool.IsClosed_s(edge.wrapped, face.wrapped):
                continue
            count = 2 if edge.geom_type == GeomType.LINE else max(8, min(72, int(edge.length)))
            cells.InsertNextCell(count)
            for k in range(count):
                p = edge.position_at(k / (count - 1))
                cells.InsertCellPoint(pts.InsertNextPoint(p.X, p.Y, p.Z))
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetLines(cells)
    return poly


def mesh(path, at=(0, 0, 0)):
    """An STL file as a surface and its sharp edges."""
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(path))
    move = vtk.vtkTransform()
    move.Translate(*at)
    moved = vtk.vtkTransformFilter()
    moved.SetTransform(move)
    moved.SetInputConnection(reader.GetOutputPort())
    edges = vtk.vtkFeatureEdges()
    edges.SetInputConnection(moved.GetOutputPort())
    edges.SetFeatureAngle(35)
    edges.BoundaryEdgesOff()
    edges.NonManifoldEdgesOff()
    edges.ManifoldEdgesOff()
    edges.ColoringOff()
    edges.Update()
    return moved.GetOutput(), edges.GetOutput()


def lead(points):
    """The speaker lead as a round cord through `points`."""
    pts = vtk.vtkPoints()
    for p in points:
        pts.InsertNextPoint(*p)
    spline = vtk.vtkParametricSpline()
    spline.SetPoints(pts)
    source = vtk.vtkParametricFunctionSource()
    source.SetParametricFunction(spline)
    source.SetUResolution(80)
    cord = vtk.vtkTubeFilter()
    cord.SetInputConnection(source.GetOutputPort())
    cord.SetRadius(1.3)
    cord.SetNumberOfSides(16)
    cord.CappingOn()
    cord.Update()
    return (cord.GetOutput(), None, WIRE)


def solid(shape, colour):
    return (surface(shape), outline(shape), colour)


def font(size):
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def arrow(draw, a, b):
    draw.line([a, b], fill=ARROW, width=3)
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = max((dx * dx + dy * dy) ** 0.5, 1e-6)
    ux, uy = dx / n, dy / n
    head, half = 13, 5.5
    back = (b[0] - ux * head, b[1] - uy * head)
    draw.polygon([b, (back[0] - uy * half, back[1] + ux * half), (back[0] + uy * half, back[1] - ux * half)],
                 fill=ARROW)


def spread(rows, gap, top, bottom):
    """Move label centres apart so that none overlap; `rows` is [centre, height, ...]."""
    rows.sort(key=lambda r: r[0])
    for _ in range(200):
        moved = False
        for upper, lower in zip(rows, rows[1:]):
            need = (upper[1] + lower[1]) / 2 + gap
            if lower[0] - upper[0] < need:
                push = (need - (lower[0] - upper[0])) / 2
                upper[0] -= push
                lower[0] += push
                moved = True
        for r in rows:
            r[0] = min(max(r[0], top + r[1] / 2), bottom - r[1] / 2)
        if not moved:
            break


def picture(out, name, items, view, up=(0, 0, 1), labels=(), arrows=(), flat=False, flip=False,
            width=1000, height=900, size=17, zoom=1.25, span=None):
    """Draw `items` seen from the direction `view` and write `name`.png.

    labels are (text, point, side) with side "L", "R" or "B"; arrows are (from, to). Points are
    positions in the stack. `flip` turns the whole scene upside down, as it lies on the bench.
    `zoom` enlarges a view in perspective; `span` is the height in millimetres that a flat view shows.
    """
    turn = vtk.vtkTransform()
    if flip:
        turn.RotateX(180)
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1, 1, 1)
    for faces, edges, colour in items:
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(faces)
        normals.SplittingOn()
        normals.SetFeatureAngle(40)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.SetUserTransform(turn)
        look = actor.GetProperty()
        look.SetColor(*colour)
        shiny = colour in (BRASS, STEEL)
        look.SetAmbient(0.22)
        look.SetDiffuse(0.78)
        look.SetSpecular(0.45 if shiny else 0.06)
        look.SetSpecularPower(30)
        renderer.AddActor(actor)
        if edges is not None:
            line_mapper = vtk.vtkPolyDataMapper()
            line_mapper.SetInputData(edges)
            lines = vtk.vtkActor()
            lines.SetMapper(line_mapper)
            lines.SetUserTransform(turn)
            lines.GetProperty().SetColor(0.12, 0.12, 0.14)
            lines.GetProperty().SetLineWidth(1.3 * SCALE)
            lines.GetProperty().LightingOff()
            renderer.AddActor(lines)
    vtk.vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
    kit = vtk.vtkLightKit()
    kit.SetKeyLightIntensity(0.95)
    kit.SetKeyToFillRatio(2.2)
    kit.SetKeyToHeadRatio(3.0)
    kit.AddLightsToRenderer(renderer)
    renderer.SetUseSSAO(True)
    renderer.SetSSAORadius(12)
    renderer.SetSSAOBias(0.6)
    renderer.SetSSAOKernelSize(128)
    renderer.SetSSAOBlur(True)

    window = vtk.vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.SetMultiSamples(0)
    window.SetSize(width * SCALE, height * SCALE)
    window.AddRenderer(renderer)
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(0, 0, 0)
    camera.SetPosition(*view)
    camera.SetViewUp(*up)
    camera.SetViewAngle(18)
    camera.SetParallelProjection(flat)
    renderer.ResetCamera()
    if flat:
        camera.SetParallelScale(span / 2 if span else camera.GetParallelScale() * 0.8)
    else:
        camera.Zoom(zoom)
    renderer.ResetCameraClippingRange()
    window.Render()

    def place(point):
        where = vtk.vtkCoordinate()
        where.SetCoordinateSystemToWorld()
        where.SetValue(*turn.TransformPoint(*point))
        x, y = where.GetComputedDoubleDisplayValue(renderer)
        return x / SCALE, height - y / SCALE

    grab = vtk.vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.SetInputBufferTypeToRGB()
    grab.ReadFrontBufferOff()
    grab.Update()
    data = grab.GetOutput()
    w, h, _ = data.GetDimensions()
    pixels = vtk_to_numpy(data.GetPointData().GetScalars()).reshape(h, w, 3)[::-1]
    shot = Image.fromarray(pixels.copy()).resize((width, height), Image.LANCZOS)

    marks = [(text, place(point), side) for text, point, side in labels]
    lines = [(place(a), place(b)) for a, b in arrows]

    # keep the drawn part of the view, then add room for the labels
    ink = shot.convert("L").point(lambda v: 255 if v < 250 else 0).getbbox() or (0, 0, width, height)
    xs = [ink[0], ink[2]] + [p[0] for _, p, _ in marks] + [p[0] for pair in lines for p in pair]
    ys = [ink[1], ink[3]] + [p[1] for _, p, _ in marks] + [p[1] for pair in lines for p in pair]
    pad = 26
    box = (int(max(min(xs) - pad, 0)), int(max(min(ys) - pad, 0)),
           int(min(max(xs) + pad, width)), int(min(max(ys) + pad, height)))
    shot = shot.crop(box)
    marks = [(t, (p[0] - box[0], p[1] - box[1]), s) for t, p, s in marks]
    lines = [tuple((p[0] - box[0], p[1] - box[1]) for p in pair) for pair in lines]

    face = font(size)
    probe = ImageDraw.Draw(shot)

    def extent(text):
        left, top, right, bottom = probe.multiline_textbbox((0, 0), text, font=face, spacing=3)
        return right - left, bottom - top

    wide = {side: max([extent(t)[0] for t, _, s in marks if s == side], default=0) for side in "LRB"}
    tall = max([extent(t)[1] for t, _, s in marks if s == "B"], default=0)
    left = wide["L"] + 44 if wide["L"] else 0
    right = wide["R"] + 44 if wide["R"] else 0
    under = tall + 40 if tall else 0
    for text, p, side in marks:
        if side == "B":                     # a label under the view may be wider than the view
            left = max(left, int(extent(text)[0] / 2 - p[0]) + 10)
            right = max(right, int(p[0] + extent(text)[0] / 2 - shot.width) + 10)
    sheet = Image.new("RGB", (left + shot.width + right, shot.height + under), "white")
    sheet.paste(shot, (left, 0))
    draw = ImageDraw.Draw(sheet)

    for a, b in lines:
        arrow(draw, (a[0] + left, a[1]), (b[0] + left, b[1]))
    for side in "LR":
        rows = [[p[1], extent(t)[1], t, p] for t, p, s in marks if s == side]
        spread(rows, 12, 6, shot.height - 6)
        for centre, tall_row, text, p in rows:
            px, py = p[0] + left, p[1]
            if side == "L":
                x = left - 30 - extent(text)[0]
                elbow = (left - 22, centre)
            else:
                x = left + shot.width + 30
                elbow = (left + shot.width + 22, centre)
            draw.line([elbow, (px, py)], fill=INK, width=1)
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=INK)
            draw.multiline_text((x, centre - tall_row / 2 - 3), text, font=face, fill=INK, spacing=3,
                                align="right" if side == "L" else "left")
    for text, p, side in marks:
        if side != "B":
            continue
        px = p[0] + left
        top = shot.height + 14
        draw.line([(px, p[1]), (px, top - 4)], fill=INK, width=1)
        draw.ellipse([px - 3, p[1] - 3, px + 3, p[1] + 3], fill=INK)
        draw.multiline_text((px - extent(text)[0] / 2, top), text, font=face, fill=INK, spacing=3,
                            align="center")
    sheet.save(out / f"{name}.png", optimize=True)
    print(f"{name}.png {sheet.width} x {sheet.height}")


def up(shape, dz):
    return Pos(0, 0, dz) * shape


def drops(points, lift, gap=3.0):
    """Arrows from `lift` above each point down to just above it."""
    return [((x, y, z + lift), (x, y, z + gap)) for x, y, z in points]


def columns_at(z):
    """The centres of the six corner columns at height `z`."""
    return [(E.BOSS_AT * math.cos(math.radians(60 * k)), E.BOSS_AT * math.sin(math.radians(60 * k)), z)
            for k in range(6)]


# ---- the pictures ---------------------------------------------------------------------------

def main(out):
    out.mkdir(parents=True, exist_ok=True)
    placed = E.parts()
    base, body, deck = placed["base"], placed["body"], placed["deck"]
    board, driver = placed["board"], placed["driver"]
    flange = Z_BODY + E.BAFFLE                  # underside of the driver's flange
    seal_top = Pos(0, 0, Z_DECK) * E.deck_gasket()
    seal_driver = Pos(0, 0, flange) * E.driver_gasket()
    cord_inside = [(0, 31, flange + 10), (6, 30, flange + 40), (16, -10, flange + 75), (*E.LEAD_HOLE, Z_DECK - 6)]

    # 1. the finished case
    whole = [solid(base, IVORY), solid(body, IVORY), solid(deck, IVORY), solid(board, BOARD),
             solid(driver, DRIVER), solid(board_screws(Z_BOARD + E.BOARD_THICK), STEEL)]
    picture(out, "overview", whole, (-150, -260, 150), width=900, height=1000, labels=[
        ("board, microphones up", (-20, -20, Z_BOARD + 1.6), "L"),
        ("deck", (-40, -43, Z_DECK + 8), "L"),
        ("body:\nsealed speaker chamber", (-40, -43, Z_BODY + 60), "L"),
        ("sound leaves\nall round", (-30, -43, Z_BODY - 9), "L"),
        ("base", (-30, -47, 2), "L"),
        ("power, OTG, headset", (0, -47, Z_BOARD - 3), "R"),
        ("air slots", (-40.9, -23.6, Z_DECK + 12), "L"),
        ("pillar, one under\neach corner", (E.BOSS_AT / 2, -E.BOSS_AT * 0.866, Z_BODY - 9), "R"),
    ])

    # 2. cut through the middle, seen from the south
    def half(shape):
        return opened(shape, 0.0)
    cut = [solid(half(base), IVORY), solid(half(body), IVORY), solid(half(deck), IVORY),
           solid(half(board), BOARD), solid(half(driver), DRIVER),
           solid(half(column_inserts(Z_BODY)), BRASS), solid(half(column_inserts(Z_DECK - 4)), BRASS),
           solid(half(baffle_inserts(flange - 4)), BRASS),
           solid(half(base_screws(Z_BODY - 9)), STEEL), solid(half(deck_screws(Z_DECK + E.DECK_FLOOR)), STEEL),
           solid(half(driver_screws(flange + E.FLANGE_THICK)), STEEL),
           solid(half(board_screws(Z_BOARD + E.BOARD_THICK)), STEEL),
           solid(half(seal_top), FOAM)]
    picture(out, "section", cut, (0, -400, 60), flat=True, width=900, height=1100, labels=[
        ("board", (-30, 0, Z_BOARD + 0.8), "L"),
        ("post under the board,\n17 mm", (-23.8, 14.9, Z_BOARD - 8), "L"),
        ("deck floor, 4 mm:\nlid of the chamber", (-15, 0, Z_DECK + 2), "L"),
        ("M3 x 8, deck to body", (-E.BOSS_AT, 0, Z_DECK + 5), "L"),
        ("insert, top of column", (-E.BOSS_AT - 2, 0, Z_DECK - 2), "L"),
        ("corner column", (-E.BOSS_AT, 0, Z_BODY + 60), "L"),
        ("insert, foot of column", (-E.BOSS_AT - 2, 0, Z_BODY + 2), "L"),
        ("M3 x 14, base to body,\nhead sunk in the pillar", (-E.BOSS_AT, 0, 10), "L"),
        ("gasket", (E.INNER_FLATS / 2 + 1.5, 0, Z_DECK), "R"),
        ("chamber, 0.59 litre,\nloosely filled with wadding", (20, 0, Z_BODY + 80), "R"),
        ("driver magnet", (10, 0, flange + 35), "R"),
        ("M3 x 6 and washer,\ninto an insert in the baffle", (H, H, flange + 2.5), "R"),
        ("baffle, 6 mm", (36, 0, Z_BODY + 3), "R"),
        ("gap, 18 mm", (36, 0, Z_BODY - 9), "R"),
        ("cone on the base", (14, 0, E.BASE_PLATE + 6), "R"),
        ("base plate", (25, 0, 2), "R"),
    ])

    # 3. everything, pulled apart along the centre line
    apart = [
        solid(up(feet(-2.5), -16), RUBBER),
        solid(up(base_screws(Z_BODY - 9), -42), STEEL),
        solid(base, IVORY),
        solid(up(column_inserts(Z_BODY), 14), BRASS),
        solid(up(body, 34), IVORY),
        solid(up(column_inserts(Z_DECK - 4), 48), BRASS),
        solid(up(baffle_inserts(flange - 4), 185), BRASS),
        solid(up(seal_driver, 200), FOAM),
        solid(up(driver, 215), DRIVER),
        solid(up(driver_screws(flange + E.FLANGE_THICK), 280), STEEL),
        solid(up(seal_top, 205), FOAM),
        solid(up(deck, 223), IVORY),
        solid(up(deck_screws(Z_DECK + E.DECK_FLOOR), 262), STEEL),
        solid(up(soft_washers(Z_BOARD - 1), 268), RUBBER),
        solid(up(board, 300), BOARD),
        solid(up(board_screws(Z_BOARD + E.BOARD_THICK), 332), STEEL),
    ]
    picture(out, "exploded", apart, (-150, -330, 130), width=560, height=1050, size=16, zoom=1.9, labels=[
        ("4 x M3 x 8", (E.BOARD_HOLES[2][0], E.BOARD_HOLES[2][1], Z_BOARD + 332 + 3), "L"),
        ("board", (-25, -30, Z_BOARD + 300 + 1.6), "L"),
        ("4 x soft washer", (E.BOARD_HOLES[2][0], E.BOARD_HOLES[2][1], Z_BOARD + 268), "L"),
        ("6 x M3 x 8", (-E.BOSS_AT / 2, -E.BOSS_AT * 0.866, Z_DECK + 262 + 5), "L"),
        ("deck", (-40, -43, Z_DECK + 223 + 10), "L"),
        ("gasket", (-30, -46, Z_DECK + 205 + 0.5), "L"),
        ("4 x M3 x 6 with washer", (-H, -H, flange + 280 + 3), "L"),
        ("driver, Dayton ND65-4", (-22, -22, flange + 215 + 14), "L"),
        ("gasket under the flange", (-28, -28, flange + 200 + 1), "L"),
        ("4 x insert, in the baffle", (-H, -H, flange + 185 - 2), "L"),
        ("6 x insert, top of the columns", (-E.BOSS_AT / 2, -E.BOSS_AT * 0.866, Z_DECK + 48), "R"),
        ("body", (30, -46, Z_BODY + 34 + 55), "R"),
        ("6 x insert, foot of the columns", (E.BOSS_AT / 2, -E.BOSS_AT * 0.866, Z_BODY + 14 + 2), "R"),
        ("base", (30, -47, 2), "R"),
        ("6 x M3 x 14", (E.BOSS_AT / 2, -E.BOSS_AT * 0.866, Z_BODY - 9 - 42 - 1), "R"),
        ("3 x foot, 10 mm", (0, -30, -17), "R"),
    ])

    # 4. the fasteners side by side
    row = []
    names = []
    kit = [
        ("M3 insert\n5 mm outside, 4 long\n16", Pos(0, 0, -4) * insert(), BRASS),
        ("M3 x 14\nbase to body\n6", E.screw(14), STEEL),
        ("M3 x 8\ndeck to body\n6", E.screw(8), STEEL),
        ("M3 x 6, washer\ndriver to baffle\n4", Pos(0, 0, 0.5) * E.screw(6) + tube(7.0, 3.2, 0.5), STEEL),
        ("M3 x 8 and soft washer\nboard to post\n4 of each", Pos(-4, 0, 0) * E.screw(8), STEEL),
        ("foot, 10 mm\nunder the base\n3", Pos(0, 0, -2.5) * Cylinder(5, 2.5, align=LOW), RUBBER),
    ]
    for k, (text, shape, colour) in enumerate(kit):
        x = k * 31.0
        row.append(solid(Pos(x, 0, 0) * shape, colour))
        names.append((text, (x, 0, -14.5), "B"))
    row.append(solid(Pos(4 * 31.0 + 5, 0, -1) * tube(6.4, 3.0, 1.0), RUBBER))
    picture(out, "fasteners", row, (0, -300, 0), flat=True, width=1150, height=300, size=15, span=48, labels=names)

    # 5. step 1: sixteen inserts
    shut = solid(body, IVORY)
    top = columns_at(Z_DECK - 4)
    picture(out, "step1-top", [shut, solid(up(column_inserts(Z_DECK - 4), 18), BRASS)], (-120, -230, 260),
            width=760, height=800, arrows=drops(top, 17, 6),
            labels=[("6 x insert,\nflush with the top face", (top[4][0], top[4][1], top[4][2] + 20), "L")])
    foot = columns_at(Z_BODY + 4)
    picture(out, "step1-foot", [shut, solid(up(column_inserts(Z_BODY), -18), BRASS)], (-120, -230, 260),
            flip=True, width=760, height=800,
            arrows=[((x, y, z - 21), (x, y, z - 10)) for x, y, z in foot],
            labels=[("6 x insert,\nflush with the bottom face", (foot[2][0], foot[2][1], foot[2][2] - 20), "L"),
                    ("driver opening,\noutside face", (0, -24, Z_BODY), "R")])
    open_body = solid(opened(body), IVORY)
    seats = [(x, y, flange) for x, y in DRIVER_AT]
    picture(out, "step1-baffle", [open_body, solid(up(baffle_inserts(flange - 4), 22), BRASS)], (-60, -330, 190),
            width=820, height=900, arrows=drops(seats, 21, 6),
            labels=[("4 x insert, set from inside,\nflush with the baffle", (-H, -H, flange + 22), "L"),
                    ("front wall cut away\nin this picture only", (30, -35.0, Z_BODY + 60), "R")])

    # 6. step 2 and 3: driver and lead
    lift = 44
    picture(out, "step2-driver", [
        open_body, solid(baffle_inserts(flange - 4), BRASS), solid(up(seal_driver, 12), FOAM),
        solid(up(driver, lift), DRIVER), solid(up(driver_screws(flange + E.FLANGE_THICK), lift + 16), STEEL),
        lead([(0, 31, flange + lift + 10), (4, 32, flange + lift + 40), (10, 20, Z_DECK + 10), (30, 5, Z_DECK + 45)]),
    ], (-60, -330, 190), width=820, height=1000,
        arrows=[((-H, -H, flange + lift - 3), (-H, -H, flange + 16)), ((H, -H, flange + lift - 3), (H, -H, flange + 16))],
        labels=[("lead, soldered on\nbefore the driver goes in", (10, 20, Z_DECK + 10), "L"),
                ("4 x M3 x 6 with washer", (-H, -H, flange + lift + 19), "L"),
                ("driver, cone down", (-25, -25, flange + lift + 8), "L"),
                ("gasket under the flange", (-28, -28, flange + 13), "L"),
                ("insert", (H, -H, flange), "R"),
                ("baffle", (36, -30, flange), "R")])

    # 7. step 4: deck on the body
    seated = [open_body, solid(baffle_inserts(flange - 4), BRASS), solid(driver, DRIVER),
              solid(driver_screws(flange + E.FLANGE_THICK), STEEL), solid(opened(column_inserts(Z_DECK - 4)), BRASS)]
    lift = 46
    rise = cord_inside[:-1] + [(*E.LEAD_HOLE, Z_DECK + lift - 4), (*E.LEAD_HOLE, Z_DECK + lift + 12),
                               (12, -14, Z_DECK + lift + 40)]
    corners = columns_at(Z_DECK)
    picture(out, "step4-deck", seated + [
        solid(up(seal_top, 14), FOAM), solid(up(deck, lift), IVORY),
        solid(up(deck_screws(Z_DECK + E.DECK_FLOOR), lift + 34), STEEL), lead(rise),
    ], (-90, -330, 230), width=860, height=1150,
        arrows=[((x, y, z + lift - 3), (x, y, z + 18)) for x, y, z in (corners[3], corners[5])],
        labels=[("6 x M3 x 8", (corners[4][0], corners[4][1], Z_DECK + E.DECK_FLOOR + lift + 36), "L"),
                ("deck,\nUSB opening to the north", (-40, -43, Z_DECK + lift + 10), "L"),
                ("gasket on the top face", (corners[4][0], corners[4][1], Z_DECK + 14.5), "L"),
                ("wadding goes in here", (-10, -30, Z_BODY + 80), "L"),
                ("lead through its hole,\nthen sealed with glue", (*E.LEAD_HOLE, Z_DECK + lift + 5), "R"),
                ("insert", (corners[0][0], corners[0][1], Z_DECK), "R"),
                ("driver", (15, -20, flange + 30), "R")])

    # 8. step 5: base, with the case upside down
    under = columns_at(0)
    picture(out, "step5-base", [
        solid(body, IVORY), solid(deck, IVORY), solid(driver, DRIVER), solid(column_inserts(Z_BODY), BRASS),
        solid(up(base, -40), IVORY), solid(up(base_screws(Z_BODY - 9), -72), STEEL),
        solid(up(feet(0), -64), RUBBER),
    ], (-90, -330, 200), flip=True, width=860, height=1150,
        arrows=[((x, y, -40 + Z_BODY - 2), (x, y, Z_BODY - 13)) for x, y, z in (under[3], under[1])],
        labels=[("6 x M3 x 14", (under[2][0], under[2][1], Z_BODY - 9 - 72 - 2), "L"),
                ("base, cone towards the driver", (-20, 47, -38), "L"),
                ("pillar over each column", (under[2][0], under[2][1], -40 + Z_BODY), "L"),
                ("case upside down\non a soft cloth", (-40, 43, Z_BODY + 60), "L"),
                ("3 x foot,\nin the shallow recesses", (0, -30, -65.5), "R"),
                ("insert", (under[1][0], under[1][1], Z_BODY), "R"),
                ("driver", (15, 15, Z_BODY - 2), "R")])

    # 9. step 6: board
    stub = Pos(0, 0, Z_DECK - 30) * (E.body() & Pos(0, 0, E.BODY_H - 30) * Box(200, 200, 30, align=LOW))
    stub = Pos(0, 0, -(Z_DECK - 30) + Z_DECK - E.BODY_H) * stub
    lift = 40
    posts = [(x, y, Z_BOARD) for x, y in E.BOARD_HOLES]
    picture(out, "step6-board", [
        solid(stub, IVORY), solid(deck, IVORY), solid(deck_screws(Z_DECK + E.DECK_FLOOR), STEEL),
        solid(up(soft_washers(Z_BOARD), 9), RUBBER), solid(up(board, lift), BOARD),
        solid(up(board_screws(Z_BOARD + E.BOARD_THICK), lift + 26), STEEL),
        lead([(*E.LEAD_HOLE, Z_DECK + 2), (*E.LEAD_HOLE, Z_DECK + 14), (26, -30, Z_BOARD + 12), (34, -40, Z_BOARD + 30)]),
    ], (-100, -300, 260), width=900, height=1000,
        arrows=[((x, y, z + lift - 3), (x, y, z + 13)) for x, y, z in (posts[2], posts[3])],
        labels=[("4 x M3 x 8", (posts[2][0], posts[2][1], Z_BOARD + lift + 28), "L"),
                ("board, microphones up,\nUSB and Ethernet to the north", (-30, -30, Z_BOARD + lift + 1.6), "L"),
                ("soft washer on each post", (posts[2][0], posts[2][1], Z_BOARD + 9.5), "L"),
                ("post", (posts[2][0], posts[2][1], Z_BOARD - 6), "L"),
                ("lead to the speaker socket", (34, -40, Z_BOARD + 30), "R"),
                ("deck screw", (E.BOSS_AT, 0, Z_DECK + E.DECK_FLOOR + 2), "R")])

    # 10. the deck from above
    bare = E.deck()
    r = E.OUTER_FLATS / 2
    picture(out, "deck-plan", [solid(bare, IVORY)], (0, 0, 400), up=(0, 1, 0), flat=True, width=820, height=820,
            labels=[("north-west: HDMI", (-r * 0.5 - 9, r * 0.866 - 5, E.DECK_H), "L"),
                    ("west corner:\nwifi aerial above", (-E.BOSS_AT, 0, 4), "L"),
                    ("south-west: air slots", (-r * 0.866 + 2, -r * 0.5, E.DECK_H), "L"),
                    ("post for the board\n(4)", (E.BOARD_HOLES[2][0], E.BOARD_HOLES[2][1], 21), "L"),
                    ("north: two USB, Ethernet", (10, r, E.DECK_H), "R"),
                    ("north-east: micro SD", (r * 0.5 + 9, r * 0.866 - 5, E.DECK_H), "R"),
                    ("hole for a deck screw\n(6, one in each corner)", (E.BOSS_AT, 0, 4), "R"),
                    ("south-east: air slots", (r * 0.866 - 2, -r * 0.5, E.DECK_H), "R"),
                    ("hole for the speaker lead", (*E.LEAD_HOLE, 4), "R"),
                    ("south: power, OTG, headset", (10, -r, E.DECK_H), "R")])

    # 11. the TPU mounts in place of the posts
    spring_deck = HERE / "out" / "isolated-deck.stl"
    if spring_deck.exists():
        mount_z = 8.0                       # mount_z in pcb-isolation.scad
        scene = [(*mesh(spring_deck, (0, 0, Z_DECK)), IVORY), solid(stub, IVORY)]
        scene += [(*mesh(HERE / "out" / "tpu-mount.stl", (x, y, Z_DECK + mount_z + 16)), TPU)
                  for x, y in E.BOARD_HOLES]
        scene.append(solid(up(board, 52), BOARD))
        sockets = [(x, y, Z_DECK + 12) for x, y in E.BOARD_HOLES]
        picture(out, "tpu-mounts", scene, (-100, -300, 260), width=900, height=1000,
                arrows=[((x, y, z + 11), (x, y, z + 2)) for x, y, z in (sockets[2], sockets[3])],
                labels=[("board, pressed down\nbeside each hole", (-30, -30, Z_BOARD + 52 + 1.6), "L"),
                        ("4 x TPU mount,\nsplit foot down", (sockets[2][0], sockets[2][1], Z_DECK + mount_z + 26), "L"),
                        ("socket in the deck", (sockets[2][0], sockets[2][1], Z_DECK + 12), "L"),
                        ("split tip catches\nthe top of the board", (sockets[3][0], sockets[3][1], Z_DECK + mount_z + 16 + 16), "R")])

    # 12. the top cover, going on over the board
    z_top = Z_BOARD + E.BOARD_THICK             # top of the board, where the legs stand
    mics = Compound(children=[Pos(E.MIC_RADIUS * math.cos(math.radians(60 * k)),
                                  E.MIC_RADIUS * math.sin(math.radians(60 * k)), z_top)
                              * Cylinder(1.6, 0.6, align=LOW) for k in range(6)])
    lift = 34
    legs = [(x, y, z_top) for x, y in E.BOARD_HOLES]
    picture(out, "cover", [
        solid(stub, IVORY), solid(deck, IVORY), solid(deck_screws(Z_DECK + E.DECK_FLOOR), STEEL),
        solid(board, BOARD), solid(mics, RUBBER),
        solid(up(Pos(0, 0, z_top) * E.cover(), lift), IVORY),
        solid(up(Pos(0, 0, z_top) * E.cover_screws(), lift + 24), STEEL),
    ], (-100, -300, 260), width=900, height=1000,
        arrows=[((x, y, z + lift - 3), (x, y, z + 3)) for x, y, z in (legs[2], legs[3])],
        labels=[("4 x M3 x 10, down the legs\nand through the board", (legs[2][0], legs[2][1], z_top + lift + 30), "L"),
                ("cover, grille up", (-40, -20, z_top + lift + E.COVER_CLEAR + E.GRILLE), "L"),
                ("leg, one over each\nhole in the board", (legs[2][0], legs[2][1], z_top + lift + 1), "L"),
                ("microphone (6)", (E.MIC_RADIUS * 0.5, -E.MIC_RADIUS * 0.866, z_top), "R"),
                ("board on its posts", (30, -20, z_top), "R")])

    # 13. the cover from above, in place over the board
    picture(out, "cover-plan", [
        solid(Pos(0, 0, -Z_DECK) * deck, IVORY), solid(Pos(0, 0, -Z_DECK) * board, BOARD),
        solid(Pos(0, 0, -Z_DECK) * mics, RUBBER),
        solid(Pos(0, 0, E.DECK_H) * E.cover(), IVORY),
        solid(Pos(0, 0, E.DECK_H) * E.cover_screws(), STEEL),
    ], (0, 0, 400), up=(0, 1, 0), flat=True, width=820, height=820,
        labels=[("microphone under the\nmiddle of a cell (6)", (-E.MIC_RADIUS, 0, E.DECK_H), "L"),
                ("screw down a leg (4)", (E.BOARD_HOLES[2][0], E.BOARD_HOLES[2][1], E.DECK_H + 8), "L"),
                ("skirt: wrap the cloth\nround it and glue inside", (E.OUTER_FLATS / 2 - 1, 0, E.DECK_H + 8), "R"),
                ("north: USB and Ethernet", (0, E.OUTER_FLATS / 2 - 1, E.DECK_H + 8), "R")])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "assembly")
