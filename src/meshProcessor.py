import gmsh
import numpy as np
from enum import IntEnum

class BCType(IntEnum):
    FLOW_DOMAIN = 0
    INLET = 1
    OUTLET = 2
    SOLID_WALL = 3

def genCellCenTriags(filename):
    # Gmsh initialization
    gmsh.initialize()
    gmsh.open(filename)

    # Get all the nodes in the mesh
    nodeTags, coord, _ = gmsh.model.mesh.getNodes(dim=-1, tag=-1)
    coords = coord.reshape(-1, 3)

    # Create map from node tags to row indices in coords
    mapNodeTagToIdx = {nodeTags[i] : i for i in range(coords.shape[0])}

    # Get all the physical groups of dimension 1D (curves)
    physGroups = gmsh.model.getPhysicalGroups(dim=1)

    # Boundary edges
    boundEdges = {}

    # Loop over physical groups
    for physDim, physTag in physGroups:

        # Get the name of the group associated with dim=physDim and tag=physTag
        physName = gmsh.model.getPhysicalName(physDim, physTag)

        # Get the curve entities belonging to the physical group
        curveTags = gmsh.model.getEntitiesForPhysicalGroup(physDim, physTag)

        # Loop over curve entities
        for curveTag in curveTags:
            
            # Get the elements belonging to the curve entity
            curveElemTypes, curveElemTags, curveElemNodeTags = gmsh.model.mesh.getElements(dim=physDim, tag=curveTag)

            # Loop over all element types
            for elemType, _, elemNodeTags in zip(curveElemTypes, curveElemTags, curveElemNodeTags):
                
                # Only 2-node line elements
                if elemType != 1:
                    raise ValueError("The mesh contains 1D elements other than 2-node line elements. Mesh must be first-order.")

                elemNodeTags = elemNodeTags.reshape(-1, 2)

                for n1Tag, n2Tag in elemNodeTags:

                    n1Idx = mapNodeTagToIdx[n1Tag]
                    n2Idx = mapNodeTagToIdx[n2Tag]

                    match physName:
                        case "inlet":
                            bc = BCType.INLET
                        case "outlet":
                            bc = BCType.OUTLET
                        case "solid_wall":
                            bc = BCType.SOLID_WALL
                        case _:
                            raise ValueError(f"Unknown boundary physical group: {physName}")

                    boundEdges[tuple(sorted((n1Idx, n2Idx)))] = bc

    # Get all 3-node triangles
    triTags, triNodeTags = gmsh.model.mesh.getElementsByType(2, tag=-1)
    triNodeTags = triNodeTags.reshape(-1, 3)

    # Vector of trianlge indices
    triNodeIdxs = np.array([
        [mapNodeTagToIdx[n1], mapNodeTagToIdx[n2], mapNodeTagToIdx[n3]]
        for n1, n2, n3 in triNodeTags], dtype=int)
    
    # Dictionary of edges { (edgeNode1Idx, edgeNode2Idx) : { "cells" : [leftTriagIdx, rightTriagIdx]
    #                                                        "bc" : BCType
    #                                                        "nUnit" : np.array([nx, ny])}}
    edges = {}

    # Triangle areas
    triAreas = np.zeros((triNodeTags.shape[0]), dtype=float)
    # Triangle characteristic size
    triSizes = np.zeros_like(triAreas)
    # Triangle centers
    triCenters = np.zeros((triNodeTags.shape[0], 3), dtype=float)

    # Loop over all triangles
    for triIdx, nodeIdxs in enumerate(triNodeIdxs):

        node1Idx, node2Idx, node3Idx = nodeIdxs

        p1 = coords[node1Idx]
        p2 = coords[node2Idx]
        p3 = coords[node3Idx]

        signedArea = 0.5 * np.cross(p2-p1, p3-p1)[2]

        triArea = np.abs(signedArea)

        semiPerim = 0.5 * (np.linalg.norm(p2-p1) + 
                           np.linalg.norm(p3-p2) + 
                           np.linalg.norm(p3-p1))

        triCenters[triIdx] = (p1 + p2 + p3) / 3.0
        triAreas[triIdx] = triArea
        triSizes[triIdx] = 2.0 * triArea / semiPerim

        if signedArea < 0:
            ordEdges = [
                (node1Idx, node3Idx),
                (node3Idx, node2Idx),
                (node2Idx, node1Idx),
            ]
        else:
            ordEdges = [
                (node1Idx, node2Idx),
                (node2Idx, node3Idx),
                (node3Idx, node1Idx),
            ]

        for edge in ordEdges:
            sorEdge = tuple(sorted(edge))
            revEdge = (edge[1], edge[0])

            if edge in edges:
                raise ValueError(f"Duplicate oriented edge found: {edge}")

            elif revEdge in edges:
                key = revEdge
                edges[key]["cells"].append(triIdx)

            else:
                key = edge
                edges[key] = {"cells": [triIdx]}

            if "nUnit" not in edges[key]:
                q1 = coords[key[0]]
                q2 = coords[key[1]]

                n = np.cross(q2 - q1, np.array([0.0, 0.0, 1.0]))
                nLength = np.linalg.norm(n)
                edges[key]["nUnit"] = (n / nLength)[:2]
                edges[key]["length"] = nLength

            if sorEdge in boundEdges:
                edges[key]["bc"] = boundEdges[sorEdge]
            else:
                edges[key]["bc"] = BCType.FLOW_DOMAIN

    triCenters = triCenters[:, :2]
    coords = coords[:, :2]

    # gmsh.fltk.run()

    # Gmsh deinitialization
    gmsh.finalize()

    return edges, triNodeIdxs, triCenters, triAreas, triSizes, coords

def main():
    edges, triNodeIdxs, triCenters, triAreas, triSizes, coords = genCellCenTriags("ramp_channel.msh")

    for key, val in edges.items():
        
        print(f"Edge {key}:")
        print(f"Cells (left, right): {val["cells"]}")
        print(f"BC type: {val["bc"]}")
        print(f"Unit normal (left -> right cell): {val["nUnit"]}")
        print()

if __name__ == "__main__":
    main()