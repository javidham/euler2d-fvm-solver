import sys
import gmsh
import numpy as np

gmsh.initialize()

gmsh.model.add("ramp_channel")

# Mesh resolution
lc = 0.07

T0 = 12

# Parameters
Lx = 4
Ly = 1.5

ramp_angle = 8 # degrees

x_ramp = 0.125 * Lx

# Points
p1 = gmsh.model.geo.addPoint(0, 0, 0, lc)
p2 = gmsh.model.geo.addPoint(x_ramp, 0, 0, lc)
p3 = gmsh.model.geo.addPoint(Lx, (Lx-x_ramp)*np.tan(np.deg2rad(ramp_angle)), 0, lc)
p4 = gmsh.model.geo.addPoint(Lx, Ly, 0, lc)
p5 = gmsh.model.geo.addPoint(0, Ly, 0, lc)

# Lines
l1 = gmsh.model.geo.addLine(p1, p2)
l2 = gmsh.model.geo.addLine(p2, p3)
l3 = gmsh.model.geo.addLine(p3, p4)
l4 = gmsh.model.geo.addLine(p4, p5)
l5 = gmsh.model.geo.addLine(p5, p1)

# Surface
cl1 = gmsh.model.geo.addCurveLoop([l1, l2, l3, l4, l5])
s1 = gmsh.model.geo.addPlaneSurface([cl1])

# Synchronize
gmsh.model.geo.synchronize()

# Add physical groups
gmsh.model.addPhysicalGroup(1, [l1, l2, l4], name="solid_wall")
gmsh.model.addPhysicalGroup(1, [l3], name="outlet")
gmsh.model.addPhysicalGroup(1, [l5], name="inlet")
gmsh.model.addPhysicalGroup(2, [s1], name="fluid_domain")

# Generate mesh
gmsh.model.mesh.generate(2)
gmsh.write("ramp_channel.msh")

# Visualize
if '-nopopup' not in sys.argv:
    gmsh.fltk.run()

gmsh.finalize()