import numpy as np

class Euler2D:

    @staticmethod
    def convertVtoW(V, gamma):
        
        rho = V[0]
        ux = V[1]
        uy = V[2]
        p = V[3]

        E = p / (gamma-1) + 0.5 * rho * (ux**2 + uy**2)

        return np.array([rho,
                         rho*ux,
                         rho*uy,
                         E])

    @staticmethod
    def convertWtoV(W, gamma):
        
        rho = W[0]
        ux = W[1] / rho
        uy = W[2] / rho
        E = W[3]

        p = (E - 0.5 * rho * (ux**2 + uy**2)) * (gamma-1)

        return np.array([rho,
                         ux,
                         uy,
                         p])
    
    @staticmethod
    def fluxV(V, gamma, n_unit):

        rho = V[0]
        ux = V[1]
        uy = V[2]
        p = V[3]

        nx, ny = n_unit

        E = p / (gamma-1) + 0.5 * rho * (ux**2 + uy**2)

        un = ux*nx + uy*ny

        return np.array([rho*un,
                         rho*ux*un + p*nx,
                         rho*uy*un + p*ny,
                         (E+p)*un])
    
    @staticmethod
    def fluxW(W, gamma, n_unit):

        rho = W[0]
        mx = W[1]
        ux = mx / rho
        my = W[2]
        uy = my / rho
        E = W[3]

        nx, ny = n_unit

        p = (E - 0.5 * rho * (ux**2 + uy**2)) * (gamma-1)

        un = ux*nx + uy*ny

        return np.array([rho*un,
                         mx*un + p*nx,
                         my*un + p*ny,
                         (E+p)*un])
    
    @staticmethod
    def jacobian(W, gamma, n_unit):

        rho = W[0]
        mx = W[1]
        ux = mx / rho
        my = W[2]
        uy = my / rho
        E = W[3]

        nx, ny = n_unit

        un = ux*nx + uy*ny

        q = 0.5*(ux**2 + uy**2)

        p = (E - rho*q) * (gamma-1)

        c = np.sqrt(gamma * p / rho)

        h = c**2 / (gamma-1) + q

        A = np.array([[0, nx, ny, 0],
                      [(gamma-1)*q*nx-ux*un, un-(gamma-2)*ux*nx, ux*ny-(gamma-1)*uy*nx, (gamma-1)*nx],
                      [(gamma-1)*q*ny-uy*un, uy*nx-(gamma-1)*ux*ny, un-(gamma-2)*uy*ny, (gamma-1)*ny],
                      [((gamma-1)*q-h)*un, h*nx-(gamma-1)*ux*un, h*ny-(gamma-1)*uy*un, gamma*un]])
        
        return A
    
    @staticmethod
    def diag(W, gamma, n_unit):

        rho = W[0]
        mx = W[1]
        ux = mx / rho
        my = W[2]
        uy = my / rho
        E = W[3]

        nx, ny = n_unit

        un = ux*nx + uy*ny

        q = 0.5*(ux**2 + uy**2)

        p = (E - rho*q) * (gamma-1)

        c = np.sqrt(gamma * p / rho)

        h = c**2 / (gamma-1) + q

        # Eigenvalues
        lam = np.array([un-c, un, un+c, un])

        # Right eigenvectors (columns in R)
        R = np.array([[1, 1, 1, 0],
                      [ux-c*nx, ux, ux+c*nx, ny],
                      [uy-c*ny, uy, uy+c*ny, -nx],
                      [h-c*un, q, h+c*un, ux*ny-uy*nx]])

        # Left eigenvectors (rows in L)
        L = np.array([[((gamma-1)*q+c*un)/(2*c**2), ((1-gamma)*ux-c*nx)/(2*c**2), ((1-gamma)*uy-c*ny)/(2*c**2), (gamma-1)/(2*c**2)],
                      [(c**2-(gamma-1)*q)/(c**2), (gamma-1)*ux/c**2, (gamma-1)*uy/c**2, (1-gamma)/c**2],
                      [((gamma-1)*q-c*un)/(2*c**2), ((1-gamma)*ux+c*nx)/(2*c**2), ((1-gamma)*uy+c*ny)/(2*c**2), (gamma-1)/(2*c**2)],
                      [uy*nx-ux*ny, ny, -nx, 0]])
        
        return lam, R, L
        
    @staticmethod
    def testDiag(W, gamma, n_unit):
        """
        This function provides a test for the diagonalization of the jacobian matrix A.
        It returns the residual of A - R * Lambda * L and the infinity norm of that residual.
        """

        A = Euler2D.jacobian(W, gamma, n_unit)

        lam, R, L = Euler2D.diag(W, gamma, n_unit)

        residual = A - R @ np.diag(lam) @ L

        err_abs = np.linalg.norm(residual, ord=np.inf)

        return residual, err_abs
    
    @staticmethod
    def fluxRoe(W_i, W_j, gamma, n_ij):
        """
        This function returns Roe's flux.
        """

        n_ij_mag = np.linalg.norm(n_ij)

        n_ij_unit = n_ij / n_ij_mag

        F_ij_W_i = Euler2D.fluxW(W_i, gamma, n_ij_unit)
        F_ij_W_j = Euler2D.fluxW(W_j, gamma, n_ij_unit)

        W_ij = Euler2D.calcRoeAvg(W_i, W_j, gamma)

        lam_ij, R_ij, L_ij = Euler2D.diag(W_ij, gamma, n_ij_unit)

        A_ij_abs = R_ij @ np.diag(np.abs(lam_ij)) @ L_ij

        F_ij_riemann = (0.5 * (F_ij_W_i + F_ij_W_j) - 0.5 * A_ij_abs @ (W_j - W_i)) * n_ij_mag

        return F_ij_riemann

    @staticmethod
    def calcRoeAvg(W_i, W_j, gamma):
        """
        This function returns a state vector of conservative variables that
        are Roe averages of W_i and W_j.
        """

        coef1 = gamma / (gamma - 1)

        rho_i, ux_i, uy_i, p_i = Euler2D.convertWtoV(W_i, gamma)

        s_rho_i = np.sqrt(rho_i)

        q_i = 0.5 * (ux_i**2 + uy_i**2)

        h_i = coef1 * p_i / rho_i + q_i

        rho_j, ux_j, uy_j, p_j = Euler2D.convertWtoV(W_j, gamma)

        s_rho_j = np.sqrt(rho_j)

        q_j = 0.5 * (ux_j**2 + uy_j**2)

        h_j = coef1 * p_j / rho_j + q_j

        coef2 = s_rho_i + s_rho_j

        rho_ij = s_rho_i * s_rho_j

        ux_ij = (s_rho_i * ux_i + s_rho_j * ux_j) / coef2

        uy_ij = (s_rho_i * uy_i + s_rho_j * uy_j) / coef2

        h_ij = (s_rho_i * h_i + s_rho_j * h_j) / coef2

        c2_ij = (gamma-1) * (h_ij - 0.5 * (ux_ij**2 + uy_ij**2))

        p_ij = c2_ij * rho_ij / gamma

        return Euler2D.convertVtoW(np.array([rho_ij, ux_ij, uy_ij, p_ij]), gamma)