"""Visual geometry of the 600 × 900 board used by the final recorded runs.

All distances in mm in the coordinates of the replay. The origin of the board
is (-275, -475, 0). These shapes never enter the contact solver.
"""
from math import cos, sin, pi
from xml.etree import ElementTree as ET

import numpy as np

from .geometry import PAN_Y, rz

DOCKS = {"PH1": 106., "FR1": -106., "HEX": -66.}
TRAY = (-8., 125., 0.)


def origin(tool):
    # The wall is 25 mm in front of the centre of the baseplate.
    return rz(DOCKS[tool]) @ [290. - 25., -.1778, 0.] + [0., PAN_Y, 140.]


def board(box):
    box("board", (25, -25, -9), (600, 900, 18), "e8cd9e")
    box("pedestal", (-38, -30, 70), (140, 140, 140), "d7aa70")
    for name, x, y in (("l", 77.75, 149.), ("r", 52.25, -168.)):
        box("post_stop_" + name, (x, y, 14.8), (8, 10, 29.6), "e38c3b")

    # Four actual slots facing +Y. Heads sit at z=55 and slide under both lips.
    box("board_leg", (118.5, -187.5, 22.5), (60, 10, 45), "b88346")
    box("board_back", (118.5, -186, 50), (60, 13, 10), "dcad68")
    for i, x in enumerate((96., 111., 126., 141.)):
        gap, height = (4.9, 2.75) if i < 2 else (4.2, 3.35)
        for side in (-1, 1):
            suffix = f"{i}_{side}"
            lip_width = 7.45 - gap / 2
            box("slot_" + suffix, (x + side*4.625, -176, 50),
                (5.75, 7, 10), "ddaf71")
            box("shim_" + suffix, (x + side*5.55, -179, 55 + height/2),
                (3.8, 6, height), "2e6587")
            box("lip_" + suffix, (x + side*(7.45 - lip_width/2), -179, 55.38 + height),
                (lip_width, 6, .76), "0f958b")


def _ring(asset, name, sides, inner_r, outer_r, thickness):
    """Make an annular mesh, leaving the M3 bore visible."""
    vertices, faces = [], []
    for i in range(sides):
        angle = (2*i+1)*pi/sides
        for radius, z in ((outer_r, -thickness/2), (outer_r, thickness/2),
                          (inner_r, thickness/2), (inner_r, -thickness/2)):
            vertices.extend((radius*cos(angle), radius*sin(angle), z))
        left, right = 4*i, 4*((i+1) % sides)
        for j in range(4):
            k = (j+1) % 4
            faces.extend((left+j, right+j, right+k, left+j, right+k, left+k))
    ET.SubElement(asset, "mesh", name=name, scale=".001 .001 .001",
                  vertex=" ".join(map(str, vertices)), face=" ".join(map(str, faces)))


def hardware(asset, fan, cover, geom):
    # Fan STL z datum is 3.9 mm below the physical fan frame.
    _ring(asset, "m3_washer", 32, 1.6, 3.5, .5)
    for i, x in enumerate((-41.25, 41.25)):
        for j in range(2):
            geom(fan, f"washer_{i}_{j}", (x, -x, 29.15 + .5*j),
                 c="b4cde0" if j else "7994ad", type="mesh", mesh="m3_washer")
    # Replay converts the grille's solver axes to STL axes by -45 degrees.
    _ring(asset, "m3_nut", 6, 1.5, 2.75/cos(pi/6), 2.4)
    for j in range(3):
        geom(cover, f"handle_{j}", (0, 0, 3.45 + 2.4*j), (0, 0, 45),
             c="df8524" if j != 1 else "fbad4d", type="mesh", mesh="m3_nut")
