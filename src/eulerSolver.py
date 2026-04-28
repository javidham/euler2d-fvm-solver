import numpy as np
from meshProcessor import genCellCenTriags, BCType
from eulerSystem import Euler2D

class Euler2DSolver:

    def __init__(self, meshFname, gasProperties, freeStream, CFL):

        self.gamma = gasProperties[0]
        self.R = gasProperties[1]

        self.M_inf = freeStream[0]
        self.p_inf = freeStream[1]
        self.T_inf = freeStream[2]

        self.CFL = CFL

        (self.edges, 
         self.triNodeIdxs, 
         self.triCenters, 
         self.triAreas, 
         self.triSizes, 
         self.coords) = genCellCenTriags(meshFname)

        # Calculate free stream properties
        self.rho_inf = self.p_inf / (self.R * self.T_inf)
        self.c_inf = np.sqrt(self.gamma * self.R * self.T_inf)
        self.u_inf = self.M_inf * self.c_inf
        self.v_inf = 0.0
        self.E_inf = self.p_inf / (self.gamma - 1) + 0.5 * self.rho_inf * (self.u_inf**2 + self.v_inf**2)

        self.W_inf = np.array([self.rho_inf, 
                               self.rho_inf * self.u_inf, 
                               self.rho_inf * self.v_inf,
                               self.E_inf])
        
        # Apply initial conditions
        self.W = np.empty((self.triCenters.shape[0], 4))
        self.W[:] = self.W_inf

        # Residual
        self.res = np.nan

        # Time
        self.dt_glob = np.nan
        self.dt_loc = np.nan

        self.time = 0.0

    def advance(self, pseudo=False):

        R = np.zeros_like(self.W)

        for edge, edgeProps in self.edges.items():

            noRightCell = True

            leftTriagIdx = edgeProps["cells"][0]
            WL = self.W[leftTriagIdx]
            VL = Euler2D.convertWtoV(WL, self.gamma)
            rhoL, uL, vL, pL = VL

            nUnit = edgeProps["nUnit"]
            nLength = edgeProps["length"]
            n = nUnit * nLength

            match edgeProps["bc"]:
                case BCType.FLOW_DOMAIN:

                    rightTriagIdx = edgeProps["cells"][1]
                    WR = self.W[rightTriagIdx]
                    noRightCell = False

                case BCType.INLET:
                    
                    WR = self.W_inf
                
                case BCType.OUTLET:

                    WR = WL

                case BCType.SOLID_WALL:
                    
                    nUnit_x, nUnit_y = nUnit

                    vn = uL * nUnit_x + vL * nUnit_y

                    uR = uL - 2.0 * vn * nUnit_x
                    vR = vL - 2.0 * vn * nUnit_y

                    VR = np.array([rhoL, uR, vR, pL])
                    WR = Euler2D.convertVtoW(VR, self.gamma)

                case _:
                    raise ValueError(f"Unknown BC type: {edgeProps['bc']}")

            FLR = Euler2D.fluxRoe(WL, WR, self.gamma, n)

            R[leftTriagIdx] += FLR
            if not noRightCell:
                R[rightTriagIdx] -= FLR

        if pseudo:
            self.dt_loc = self.calcDtLocal()
            self.W -= self.dt_loc[:, None] / self.triAreas[:, None] * R
        else:
            self.dt_glob = self.calcDtGlobal()
            self.W -= self.dt_glob / self.triAreas[:, None] * R
            self.time += self.dt_glob

        self.res = np.linalg.norm(R)

    def calcDtGlobal(self):

        rho = self.W[:, 0]
        u = self.W[:, 1] / rho
        v = self.W[:, 2] / rho
        E = self.W[:, 3]

        p = (self.gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2))
        c = np.sqrt(self.gamma * p / rho)

        dt = self.CFL * np.min(self.triSizes / (np.abs(u) + np.abs(v) + 2*c))

        return dt
    
    def calcDtLocal(self):

        rho = self.W[:, 0]
        u = self.W[:, 1] / rho
        v = self.W[:, 2] / rho
        E = self.W[:, 3]

        p = (self.gamma - 1.0) * (E - 0.5 * rho * (u**2 + v**2))
        c = np.sqrt(self.gamma * p / rho)

        dt = self.CFL * self.triSizes / (np.abs(u) + np.abs(v) + 2*c)

        return dt