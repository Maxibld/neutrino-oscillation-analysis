"""READ ME
All plots and values are given by neutrino_comp.py
Four different parabola method functions for each dimension
One function for other methods (generalized for multi-dimensions)
Convolution is done with weighted average instead of FFT to decrease computational time
Values for parameters are printed followed by errors. First batch is 2D, Second batch is 3D, Third batch is 4d.
"""


import numpy as np
import matplotlib.pyplot as plt
from scipy.special import gammaln
import matplotlib.gridspec as gridspec
from scipy.stats import chi2

file_path = 'data_netrino.txt'
def load_data(file_path):
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    data_to_fit_start = lines.index("Data to fit:\n") + 1
    unoscillated_flux_start = lines.index("Unoscillated flux:\n") + 1
    
    data_to_fit = []
    for line in lines[data_to_fit_start:unoscillated_flux_start - 1]:
        if line.strip():
            data_to_fit.append(float(line.strip()))
    
    unoscillated_flux = []
    for line in lines[unoscillated_flux_start:]:
        if line.strip():
            unoscillated_flux.append(float(line.strip()))
    
    return np.array(data_to_fit), np.array(unoscillated_flux)

#load data
m_i, unoscillated_flux = load_data(file_path)

E_min = 0.0
E_max = 10.0
num_bins = 200
delta_E = (E_max - E_min)/num_bins
bin_edges = np.linspace(E_min, E_max, num_bins+1)
bin_centers = [(bin_edges[i] + bin_edges[i+1])/2 for i in range(num_bins)]

m_hist = np.repeat(bin_centers, m_i.astype(int))
u_hist = np.repeat(bin_centers, unoscillated_flux.astype(int))
fig, ax1 = plt.subplots(figsize=(10, 6))
color1 = 'purple'
ax1.hist(m_hist, bins = bin_edges, color='purple', edgecolor='black', align = 'mid', alpha = 0.7, label='Observed events (oscillations)')
ax1.set_xlabel("Energy [GeV]", fontsize=14)
ax1.set_ylabel(r'Observed $\nu_{\mu}$ events', color=color1, fontsize=14)
ax1.tick_params(axis='y', labelcolor=color1)
ax1.grid(axis='y', linestyle='--', alpha=0.7)
ax2 = ax1.twinx()
color2 = 'darkorange'
ax2.hist(u_hist, bins = bin_edges, color="darkorange", edgecolor='black', align = 'mid', alpha = 0.7, label='Predicted events (no oscillations)')
ax2.set_ylabel(r'Predicted no-oscillation $\nu_{\mu}$ events', color=color2, fontsize=14)
ax2.tick_params(axis='y', labelcolor=color2)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=14)

plt.tight_layout()
plt.show()

#%%

theta_l = np.linspace(0,2*np.pi,100)
n_e = num_bins
def osc_prob(E=np.linspace(0.025, 9.975, n_e), theta=1.07 * np.pi/4, mass=2.24e-3, L=295):
    delta_m_sq = mass
    sin2_2theta = np.sin(2 * theta)**2
    delta = 1.267 * delta_m_sq * L / E
    P = 1 - sin2_2theta * np.sin(delta)**2
    return P

E_range = np.linspace(0.025, 9.975, n_e)
theta_value = np.pi / 4
delta_mass_sq_value = 2.4e-3 
plt.figure(figsize=(10, 6))
plt.plot(np.linspace(0.025, 9.975, 2000), osc_prob(E=np.linspace(0.025, 9.975, 2000)), color='purple', linewidth=2)

plt.xlabel(r'Energy [GeV]', fontsize=14)
plt.ylabel(r'Survival Probability $P_{\nu_\mu \to \nu_\mu}$', fontsize=14)
textstr = r"$\theta_{23} = (1.07) \frac{\pi}{4}$" + "\n" + r"$\Delta m^2_{23} = 2.24 \times 10^{-3} \ \mathrm{eV}^2$"
plt.text(
    7, 0.8, textstr,
    fontsize=14, 
    color="black", 
    bbox=dict(facecolor='white', edgecolor='black')
)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.legend(fontsize=12, loc='best')
plt.tight_layout()
plt.show()


def event_rate(theta_v=1.07*np.pi/4, mass_v=2.24e-3):
    E = np.linspace(0.025, 9.975, n_e)
    P = osc_prob(E=E, theta=theta_v, mass=mass_v)
    lambda_i = unoscillated_flux * P
    return lambda_i
plt.plot(E_range, event_rate())
plt.xlabel('Energy (eV)')
plt.ylabel('Oscillated event rate prediction')
plt.title('Oscillation event rate prediction VS Energy')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()


lambda_values = event_rate()

fig, ax1 = plt.subplots(figsize=(10, 6))
color1 = 'purple'
m_hist = np.repeat(bin_centers, m_i.astype(int))
ax1.hist(
    m_hist, bins=bin_edges, color=color1, edgecolor="black", align="mid", alpha=0.7,
    label="Observed events (oscillations)"
)
ax1.set_xlabel("Energy [GeV]", fontsize=14)
ax1.set_ylabel(r'Observed $\nu_{\mu}$ events', color=color1, fontsize=14)
ax1.tick_params(axis="y", labelcolor=color1)
ax1.grid(axis="y", linestyle="--", alpha=0.7)
ax2 = ax1.twinx()
color2 = 'blue'
ax2.plot(bin_centers, lambda_values, color=color2, label=r"$\lambda$ (Event rate)", lw=2)
ax2.set_ylabel(r'Event rate $\lambda$', color=color2, fontsize=14)
ax2.tick_params(axis="y", labelcolor=color2)


lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper right")
plt.title("Measured $\nu_{\mu}$ Events and Event Rate vs Energy", fontsize=16)
plt.show()
#%%
#what the detector measures is unoscillated flux multiplied by probability
#two types of variables --> how many were produced and how many survived so lamba is the prediction of the survived neutrinos
thetas = 1000
masses = 1000
T = np.pi/2
theta_l = np.linspace(0, T, thetas)
mass_l = np.linspace(1e-3, 4e-3, masses)

def NLL(theta_c):
    lambda_i = event_rate(theta_v=theta_c)
    term1 = lambda_i
    term2 = -m_i * np.log(lambda_i)
    NLL = 2 * np.sum(term1 + term2)
    return NLL

NLL_list = [NLL(theta) for theta in theta_l]

plt.plot(theta_l, NLL_list)
plt.xlabel('Theta')
plt.ylabel('NLL')
plt.title('NLL VS Theta')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

#parabola minimising
def sin(x):
    return np.sin(x)

def parab_min(func=NLL, st_points=[0.82, 0.83, 0.84], tolerance=1e-6):
    points = st_points
    r = 10
    while tolerance < r:
        new_x = 0.5 * (((points[2]**2 - points[1]**2) * func(points[0]) + 
                        (points[0]**2 - points[2]**2) * func(points[1]) + 
                        (points[1]**2 - points[0]**2) * func(points[2])) /
                       ((points[2] - points[1]) * func(points[0]) + 
                        (points[0] - points[2]) * func(points[1]) + 
                        (points[1] - points[0]) * func(points[2])))

        points.append(new_x)

        f_values = [func(p) for p in points]
        fmax_idx = np.argmax(f_values)
        del points[fmax_idx]

        fmin = min(f_values)
        r = abs(max(f_values) - func(new_x))

    min_idx = np.argmin([func(p) for p in points])
    return points[min_idx], func(points[min_idx]), points

result = parab_min(NLL, st_points=[0.82, 0.83, 0.84])
parabol_l = np.linspace(0.43, 1.03, 1000)
xmini, fmin, points = result

a = -((NLL(points[1]) - NLL(points[0])) / (points[1] - points[0]) -
     (NLL(points[2]) - NLL(points[1])) / (points[2] - points[1])) / (points[2] - points[0])
b = (NLL(points[1]) - NLL(points[0])) / (points[1] - points[0]) - a * (points[0] + points[1])
c = NLL(points[0]) - a * points[0]**2 - b * points[0]
parabola_vals = [a * theta**2 + b * theta + c for theta in parabol_l]

plt.figure(figsize=(10, 6))
plt.plot(theta_l, NLL_list, label="NLL", color="blue", lw=2)
plt.plot(parabol_l, parabola_vals, label="Fitted Parabola", color="red", linestyle="--", lw=2, alpha = 0.8)
plt.scatter(points, [NLL(p) for p in points], color="black", zorder=5, label="Parabola Minimum")
plt.axvline(x=xmini, color="green", linestyle=":", label="NLL Minimum")
theta_symmetry = np.pi / 4
plt.axvline(x=theta_symmetry, color='red', linestyle=':', linewidth=1.5, label=r'$\theta_{23} = \pi/4$')
plt.xlabel(r"$\theta_{23}$", fontsize=14)
plt.ylabel(r"NLL($\theta_{23}$)", fontsize=14)
plt.legend(fontsize=12, loc="upper right")
plt.grid(alpha=0.7)
plt.show()
print(parab_min())

#find error in theta
#using bisection method
def theta_err(xmin, fmin, func = NLL, tolerance=1e-6, max_iter=10000):

    # Find t_plus (positive direction)
    a = xmin
    b = xmin + 0.1
    
    iter_count = 0
    while iter_count < max_iter:
        c = (a + b) / 2.0
        fc = func(c) - fmin - 1
        if abs(fc) < tolerance:
            t_plus = c
            break
        if (func(a) - fmin - 1) * fc < 0:
            b = c
        else:
            a = c
        iter_count += 1
    else:
        t_plus = (a + b) / 2.0

    # Find t_minus (negative direction)
    a = xmin
    b = xmin - 0.1
    
    iter_count = 0
    while iter_count < max_iter:
        c = (a + b) / 2.0
        fc = func(c) - fmin - 1
        if abs(fc) < tolerance:
            t_minus = c
            break
        if (func(a) - fmin - 1) * fc < 0:
            b = c
        else:
            a = c
        iter_count += 1
    else:
        t_minus = (a + b) / 2.0


    return (xmin - t_minus), (t_plus - xmin)


print(theta_err(float(parab_min()[0]), float(parab_min()[1])))

def err_cur(xmin, points_l, func = NLL):
    
    #make a parabola with three points near middle --> tolerance
    points = sorted(points_l)
    f_points = [NLL(points[0]), NLL(points[1]), NLL(points[2])]
    
    #2nd derivative of quadratic interpolation:
    d = (points[1] - points[0])*(points[2] - points[0])*(points[2] - points[1])
    second_derivative = 2*(points[2]-points[1])*f_points[0]/d + 2*(points[0]-points[2])*f_points[1]/d + 2*(points[1]-points[0])*f_points[2]/d
    
    sigma_curvature = np.sqrt(1 / second_derivative)
    
    return sigma_curvature

print(err_cur(parab_min()[0], parab_min()[2]))



thetas = 1000
masses = 1000
T = np.pi/2
theta_l = np.linspace(0.5, 1.1, thetas)
mass_l = np.linspace(1.8e-3, 2.8e-3, masses)


def NLL_2d(theta_c=0.736, mass_c=2.24e-3):
    lambda_i = event_rate(theta_v = theta_c, mass_v = mass_c)
    term1 = lambda_i
    term2 = -m_i * np.log(lambda_i)
    NL = 2 * np.sum(term1 + term2)
    return NL

theta_grid, mass_grid = np.meshgrid(theta_l, mass_l)

NLL_values = np.array([[NLL_2d(theta, mass) for theta, mass in zip(row_theta, row_mass)]
                       for row_theta, row_mass in zip(theta_grid, mass_grid)])


plt.figure(figsize=(10, 6))
contour = plt.contourf(theta_grid, mass_grid, NLL_values, levels=15, cmap='viridis')
plt.colorbar(contour)
theta_symmetry = np.pi / 4
plt.axvline(x=theta_symmetry, color='red', linestyle=':', linewidth=1.5, label=r'$\theta_{23} = \pi/4$')
plt.xlabel(r'$\theta_{23}$', fontsize = 14)
plt.ylabel(r'$\Delta m^2_{23}$', fontsize = 14)
plt.grid(alpha=0.3, linestyle='--')
plt.legend(fontsize=14)
plt.show()

#%%
#2D

def mccormick(x, y):
    return np.sin(x + y) + (x - y)**2 - 1.5 * x + 2.5 * y + 1


def ackley(x, y, a=20, b=0.2, c=2 * np.pi):
    sum_sq = 0.5 * (x**2 + y**2)
    cos_sum = 0.5 * (np.cos(c * x) + np.cos(c * y))
    return -a * np.exp(-b * np.sqrt(sum_sq)) - np.exp(cos_sum) + a + np.e


def parab_min_2d(func, st_points=[[[-2, 0, 2], [-2, 0, 2]]], max_iterations=60, tolerance=1e-6):

    points_x = st_points[0]
    points_y = st_points[1]
    trajectory = []
    itera = 0
    new_y = min(points_y)
    while itera < max_iterations:
        new_x = 0.5 * (((points_x[2]**2 - points_x[1]**2) * func(points_x[0], new_y) + 
                        (points_x[0]**2 - points_x[2]**2) * func(points_x[1], new_y) + 
                        (points_x[1]**2 - points_x[0]**2) * func(points_x[2],new_y)) /
                       ((points_x[2] - points_x[1]) * func(points_x[0],new_y) + 
                        (points_x[0] - points_x[2]) * func(points_x[1],new_y) + 
                        (points_x[1] - points_x[0]) * func(points_x[2],new_y)))

        points_x.append(new_x)

        f_values = [func(p,new_y) for p in points_x]
        fmax_idx = np.argmax(f_values)
        del points_x[fmax_idx]

        trajectory.append([new_x, new_y])

        new_y = 0.5 * (((points_y[2]**2 - points_y[1]**2) * func(new_x, points_y[0]) + 
                        (points_y[0]**2 - points_y[2]**2) * func(new_x, points_y[1]) + 
                        (points_y[1]**2 - points_y[0]**2) * func(new_x, points_y[2])) /
                       ((points_y[2] - points_y[1]) * func(new_x, points_y[0]) + 
                        (points_y[0] - points_y[2]) * func(new_x, points_y[1]) + 
                        (points_y[1] - points_y[0]) * func(new_x, points_y[2])))

        points_y.append(new_y)

        f_values = [func(new_x, p) for p in points_y]
        fmax_idx = np.argmax(f_values)
        del points_y[fmax_idx]

        trajectory.append([new_x, new_y])

        itera += 1

        if len(trajectory) > 1:
            delta_x = abs(trajectory[-1][0] - trajectory[-2][0])
            delta_y = abs(trajectory[-1][1] - trajectory[-2][1])
            if delta_x < tolerance and delta_y < tolerance:
                print(f"Converged in {itera} iterations.")
                break
    x_min = min(points_x, key=lambda p: func(p, new_y))
    y_min = min(points_y, key=lambda p: func(new_x, p))

    return [x_min, y_min], func(x_min, y_min), trajectory

def simulated_annealing_4d(func, initial_point, bounds, max_iter=3000, T0=1, cooling_rate=0.99):

    current_point = np.array(initial_point)
    current_value = func(*current_point)
    best_point = np.copy(current_point)
    best_value = current_value

    T = T0 
    trajectory = [current_point.tolist()]

    index = 0
    for i in range(max_iter):
        new_point = np.copy(current_point)
        for j in range(len(new_point)):
            step_size = T * 0.1 * (bounds[j][1] - bounds[j][0])
            perturb = np.random.uniform(-step_size, step_size)
            new_point[j] = new_point[j] + perturb

            if new_point[j] < bounds[j][0]:
                new_point[j] = bounds[j][0]
            elif new_point[j] > bounds[j][1]:
                new_point[j] = bounds[j][1]


        new_value = func(*new_point)
        delta_e = new_value - current_value

        if delta_e < 0 or np.random.rand() < np.exp(-delta_e / T):
            current_point = new_point
            current_value = new_value
            trajectory.append(new_point.tolist())

            if new_value < best_value:
                best_point = new_point
                best_value = new_value
                index = i

        T *= cooling_rate

        if T < 1e-8:
            break

    return best_point, best_value, trajectory, i + 1, index

def newton_method(func, initial_point, bounds=None, tolerance=1e-6, max_iter=1000):

    def gaussian_elimination(A, b):

        n = len(A)
        A = A.astype(float)
        b = b.astype(float)
        for i in range(n):
            max_row = max(range(i, n), key=lambda r: abs(A[r, i]))
            if A[max_row, i] == 0:
                raise ValueError("Matrix is singular.")

            A[[i, max_row]] = A[[max_row, i]]
            b[[i, max_row]] = b[[max_row, i]]
            for j in range(i + 1, n):
                factor = A[j, i] / A[i, i]
                A[j, i:] -= factor * A[i, i:]
                b[j] -= factor * b[i]

        x = np.zeros_like(b)
        for i in range(n - 1, -1, -1):
            x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]
        return x

    def gradient(func, x, h=1e-5):
        grad = np.zeros(len(x))
        for i in range(len(x)):
            x_step = np.array(x)
            x_step[i] += h
            grad[i] = (func(*x_step) - func(*x)) / h
        return grad

    def hessian(func, x, h=1e-5):
        n = len(x)
        hess = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                x_ij1 = np.array(x)
                x_ij2 = np.array(x)
                x_ij3 = np.array(x)
                x_ij4 = np.array(x)

                x_ij1[i] += h; x_ij1[j] += h
                x_ij2[i] += h; x_ij2[j] -= h
                x_ij3[i] -= h; x_ij3[j] += h
                x_ij4[i] -= h; x_ij4[j] -= h

                hess[i, j] = (func(*x_ij1) - func(*x_ij2) - func(*x_ij3) + func(*x_ij4)) / (4 * h**2)
        return hess

    x = np.array(initial_point)
    trajectory = [x.tolist()]
    reg_param = 1e-6

    for i in range(max_iter):
        grad = gradient(func, x)
        hess = hessian(func, x)

        hess_reg = hess + np.eye(len(x)) * reg_param #in case hessian is 0
        delta_x = -gaussian_elimination(hess_reg, grad)


        x_new = x + delta_x

        for j in range(min(len(bounds), len(x_new))):
            x_new[j] = max(min(x_new[j], bounds[j][1]), bounds[j][0])
        trajectory.append(x_new.tolist())
        if np.linalg.norm(delta_x) < tolerance or np.linalg.norm(grad) < tolerance:
            print(f"Converged in {i + 1} iterations.")
            return x_new, func(*x_new), i + 1, trajectory

        x = x_new

    print("Maximum iterations reached without convergence.")
    return x, func(*x), max_iter, trajectory

def quasi_newton_DFP(func, initial_point, bounds=None, tolerance=1e-8, max_iter=500):

    def gradient(func, x, h=1e-5):
        grad = np.zeros(len(x))
        for i in range(len(x)):
            x_step_forward = np.array(x)
            x_step_backward = np.array(x)
            x_step_forward[i] += h
            x_step_backward[i] -= h
            grad[i] = (func(*x_step_forward) - func(*x_step_backward)) / (2 * h) #central diff
        return grad

    x = np.array(initial_point)
    n_params = len(x)
    B_inv = np.eye(n_params)
    trajectory = [x.tolist()]

    for i in range(max_iter):
        grad = gradient(func, x)

        grad_norm = np.linalg.norm(grad)
        if grad_norm < tolerance:
            print(f"Converged in {i + 1} iterations with gradient norm: {grad_norm}")
            return x, func(*x), i + 1, trajectory
        p = -B_inv @ grad

        alpha = 1.0
        c = 1e-4
        while True:
            x_new = x + alpha * p
            for j in range(min(len(bounds), len(x_new))): 
                x_new[j] = max(min(x_new[j], bounds[j][1]), bounds[j][0])
            if func(*x_new) <= func(*x) + c * alpha * grad @ p: #amijo
                break
            alpha *= 0.5

        s = x_new - x
        y = gradient(func, x_new) - grad

        ys = y @ s
        if ys > 1e-10:
            By = B_inv @ y
            B_inv += np.outer(s, s) / ys - np.outer(By, By) / (y @ By)

        x = x_new
        trajectory.append(x.tolist())

    print("Maximum iterations reached without full convergence.")
    return x, func(*x), max_iter, trajectory

def theta_err_2d(min_point, fmin, tolerance=1e-6, max_iter=10000):

    theta_min, mass_min = min_point

    def bisection_1d(a, b, fixed_value, vary_dim, fmin):

        iter_count = 0
        while iter_count < max_iter:
            c = (a + b) / 2.0
            if vary_dim == 'theta':
                fc = NLL_2d(c, fixed_value) - fmin - 1
            elif vary_dim == 'mass':
                fc = NLL_2d(fixed_value, c) - fmin - 1
            
            if abs(fc) < tolerance:
                return c
            if vary_dim == 'theta':
                if (NLL_2d(a, fixed_value) - fmin - 1) * fc < 0:
                    b = c
                else:
                    a = c
            elif vary_dim == 'mass':
                if (NLL_2d(fixed_value, a) - fmin - 1) * fc < 0:
                    b = c
                else:
                    a = c
            iter_count += 1
        
        return (a + b) / 2.0

    a, b = theta_min, theta_min + 0.1
    theta_plus = bisection_1d(a, b, mass_min, 'theta', fmin)
    a, b = theta_min, theta_min - 0.1
    theta_minus = bisection_1d(a, b, mass_min, 'theta', fmin)
    a, b = mass_min, mass_min + 0.1
    mass_plus = bisection_1d(a, b, theta_min, 'mass', fmin)
    a, b = mass_min, mass_min - 0.1
    mass_minus = bisection_1d(a, b, theta_min, 'mass', fmin)

    return ((theta_min - theta_minus), (theta_plus - theta_min)), ((mass_min - mass_minus), (mass_plus - mass_min))

start_points = [[-0.4, 0.1, 0.4], [-0.3, -0.2, 0.1]]

result = parab_min_2d(func=ackley, st_points=start_points, max_iterations=100)
min_point_P, min_value, trajectory = result
trajectory_P = np.array(trajectory[:10])
bounds = [
    (-5, 5),       # theta
    (-5, 5),     # mass
]


initial_point = [0.1, -0.1]


best_point_4d, best_value_4d, trajectory_4d, iterations_4d, index_best = simulated_annealing_4d(
    func=ackley,
    initial_point=initial_point,
    bounds=bounds,
    max_iter=3000,
    T0=1,
    cooling_rate=0.999
)

trajectory_4d_SA = np.array(trajectory_4d)
threshold = 0.1
distances = np.linalg.norm(trajectory_4d_SA - best_point_4d, axis=1)
near_minimum_indices = np.where(distances <= threshold)[0]
near_minimum_trajectory = trajectory_4d_SA[near_minimum_indices[-10:]]

initial_point = [0.3, 0.25]#[0.9, 2.15e-3]
result = quasi_newton_DFP(
    func=ackley, 
    initial_point=initial_point,
    bounds=bounds,
    tolerance=1e-8,
    max_iter=500
)


min_point_QN, min_value_QN, iterations, trajectory = result
trajectory_QN = np.array(trajectory)

initial_point = [0.1, -0.1]
result = newton_method(
    func=ackley, 
    initial_point=initial_point,
    bounds=bounds,
    tolerance=1e-8,
    max_iter=500
)


min_point_N, min_value_N, iterations, trajectory = result
trajectory_N = np.array(trajectory)

theta_vals = np.linspace(-1, 1, 100)
mass_vals = np.linspace(-1, 1, 100)
theta_grid, mass_grid = np.meshgrid(theta_vals, mass_vals)


NLL_values = np.array([
    [ackley(theta, mass) for mass in mass_vals]
    for theta in theta_vals
])

fig = plt.figure(figsize=(6, 12))
gs = gridspec.GridSpec(2, 2, width_ratios=[1, 0.05], height_ratios=[1, 1], wspace=0.2, hspace=0.2)


ax1 = fig.add_subplot(gs[0, 0])
contour1 = ax1.contourf(theta_grid, mass_grid, NLL_values, levels=15, cmap="viridis")
ax1.plot(trajectory_QN[:, 0], trajectory_QN[:, 1], 'bo-', alpha = 0.5, label='Trajectory Quasi-Newton (DFP)')
ax1.scatter(min_point_QN[0], min_point_QN[1], color="blue", edgecolor="black", s=100, label="Minimum Quasi-Newton")
ax1.plot(trajectory_N[:, 0], trajectory_N[:, 1], 'go-', alpha = 0.5, label='Trajectory Newton')
ax1.scatter(min_point_N[0], min_point_N[1], color="green", edgecolor="black", s=100, label="Minimum Newton")
ax1.plot(trajectory_P[:, 0], trajectory_P[:, 1], 'ro-', alpha = 0.5, label='Trajectory Univariate')
ax1.scatter(min_point_P[0], min_point_P[1], color="red", edgecolor="black", s=100, label="Minimum Univariate")
ax1.set_xlabel("x", fontsize=14)
ax1.set_ylabel("y", fontsize=14)
ax1.legend(loc="upper right", fontsize=8)
ax1.set_title("Trajectory on Ackley Function", fontsize=16)
ax1.grid(alpha=0.3, linestyle="--")


start_points = [[0, -0.3, -1], [-0.8, -1.2, -1.9]]
result = parab_min_2d(func=mccormick, st_points=start_points, max_iterations=100)
min_point_P, min_value, trajectory = result
trajectory_P = np.array(trajectory[:10])
print(trajectory_P)
bounds = [
    (-5, 5),   
    (-5, 5),     
]

initial_point = [-2, -2]

best_point_4d, best_value_4d, trajectory_4d, iterations_4d, index_best = simulated_annealing_4d(
    func=mccormick,
    initial_point=initial_point,
    bounds=bounds,
    max_iter=3000,
    T0=1,
    cooling_rate=0.999
)

trajectory_4d_SA = np.array(trajectory_4d)
threshold = 0.1
distances = np.linalg.norm(trajectory_4d_SA - best_point_4d, axis=1)
near_minimum_indices = np.where(distances <= threshold)[0]
near_minimum_trajectory = trajectory_4d_SA[near_minimum_indices[-10:]]

initial_point = [-2, -2]
result = quasi_newton_DFP(
    func=mccormick, 
    initial_point=initial_point,
    bounds=bounds,
    tolerance=1e-8,
    max_iter=500
)

min_point_QN, min_value_QN, iterations, trajectory = result
trajectory_QN = np.array(trajectory)

initial_point = [0, -1]
result = newton_method(
    func=mccormick, 
    initial_point=initial_point,
    bounds=bounds,
    tolerance=1e-8,
    max_iter=500
)

min_point_N, min_value_N, iterations, trajectory = result
trajectory_N = np.array(trajectory)
theta_vals = np.linspace(-2, 2, 100)
mass_vals = np.linspace(-4, 0, 100)
theta_grid, mass_grid = np.meshgrid(theta_vals, mass_vals)

NLL_values = np.array([
    [mccormick(theta, mass) for mass in mass_vals]
    for theta in theta_vals
])



ax2 = fig.add_subplot(gs[1, 0])
contour2 = ax2.contourf(theta_grid, mass_grid, NLL_values, levels=15, cmap="viridis")
ax2.plot(trajectory_QN[:, 0], trajectory_QN[:, 1], 'bo-', alpha=0.5, label='Trajectory Quasi-Newton (DFP)')
ax2.scatter(min_point_QN[0], min_point_QN[1], color="blue", edgecolor="black", s=100, label="Minimum Quasi-Newton")
ax2.plot(trajectory_N[:, 0], trajectory_N[:, 1], 'go-', alpha=0.5, label='Trajectory Newton')
ax2.scatter(min_point_N[0], min_point_N[1], color="green", edgecolor="black", s=100, label="Minimum Newton")
ax2.plot(trajectory_P[:, 0], trajectory_P[:, 1], 'ro-', alpha=0.5, label='Trajectory Univariate')
ax2.scatter(min_point_P[0], min_point_P[1], color="red", edgecolor="black", s=100, label="Minimum Univariate")
ax2.set_xlabel("x", fontsize=14)
ax2.set_ylabel("y", fontsize=14)
ax2.legend(loc="lower right", fontsize=8)
ax2.set_title("Trajectory on McCormick Function", fontsize=16)
ax2.grid(alpha=0.3, linestyle="--")

cbar_ax1 = fig.add_subplot(gs[0, 1])
fig.colorbar(contour1, cax=cbar_ax1, label="Ackley Function Value")
cbar_ax2 = fig.add_subplot(gs[1, 1])
fig.colorbar(contour2, cax=cbar_ax2, label="McCormick Function Value")

plt.show()

start_points = [[0.8, 0.85, 0.9], [2.2e-3, 2.25e-3, 2.3e-3]]

result = parab_min_2d(func=NLL_2d, st_points=start_points, max_iterations=100)
min_point_P, min_value, trajectory = result

print(min_point_P, min_value, "Parabola")
print(theta_err_2d(min_point_P, min_value), "Parabola err")

initial_point = [0.83, 2.23e-3]
result = newton_method(
    func=NLL_2d, 
    initial_point=initial_point,
    bounds=bounds,
    tolerance=1e-8,
    max_iter=500
)

min_point_N, min_value_N, iterations, trajectory = result

bounds = [
    (0, 1),   
    (1e-3, 3e-3),     
]

print(min_point_N, min_value_N, "Newton")
print(theta_err_2d(min_point_N, min_value_N), "Newton err")
#initial_point = [-2, -2]
result = quasi_newton_DFP(
    func=NLL_2d, 
    initial_point=initial_point,
    bounds=bounds,
    tolerance=1e-8,
    max_iter=500
)

min_point_QN, min_value_QN, iterations, trajectory = result

print(min_point_QN, min_value_QN, "Quasi-Newton")
print(theta_err_2d(min_point_QN, min_value_QN), "Quasi-Newton err")

initial_point = [0.839, 2.23e-3]
best_point_4d, best_value_4d, trajectory_4d, iterations_4d, index_best = simulated_annealing_4d(
    func=NLL_2d,
    initial_point=initial_point,
    bounds=bounds,
    max_iter=3000,
    T0=1,
    cooling_rate=0.99
)

print(best_point_4d, best_value_4d, "SA")
print(theta_err_2d(best_point_4d, best_value_4d), "SA err")

#%%

def convolve_with_gaussian(energy, spectrum, width):

    n_points = len(energy)
    reconstructed_spectrum = np.zeros(n_points)
    
    for i in range(n_points):
        #kernel mean 1.0
        gaussian_kernel = np.exp(-0.5 * ((energy - energy[i]) / width)**2)
        gaussian_kernel /= np.sum(gaussian_kernel) #normalized
        reconstructed_spectrum[i] = np.sum(gaussian_kernel * spectrum) #convolution
    return reconstructed_spectrum

energy = E_range 
true_spectrum = event_rate()

plt.figure(figsize=(10, 6))
sigmas = 5
widths =  [0.05,0.1,0.15,0.2]


plt.plot(energy, true_spectrum, label=r'$\lambda$($\sigma = 0$)', color='black')
for width in widths:
    reconstructed_spectrum = convolve_with_gaussian(energy, true_spectrum, width)
    plt.plot(energy, reconstructed_spectrum, label=r'$\lambda$($\sigma = $'f'{width})')


plt.text(10, 5, r"$\theta_{23} = (1.07) \frac{\pi}{4}$, $\Delta m_{23}^{2} = 2.23 \times 10^{-3} eV^{2}$", fontsize=12, color='black', ha='right')
plt.xlabel('Energy [GeV]', fontsize = 14)
plt.ylabel(r'Expected $\lambda$ Event Rate', fontsize = 14)
plt.legend()
plt.grid(alpha=0.3)
plt.show()

def event_rate_3d(theta_v=0.785, mass_v=2.22e-3, width = 0.0736):
    E = np.linspace(0.025, 9.975, n_e)
    P = osc_prob(E=E, theta=theta_v, mass=mass_v)
    lambda_i = convolve_with_gaussian(energy, unoscillated_flux * P, width)
    return lambda_i

def NLL_3d(theta_c=0.856, mass_c=2.4e-3, width = 0.07):
    lambda_i = convolve_with_gaussian(energy, event_rate(theta_v = theta_c, mass_v = mass_c), width)
    term1 = lambda_i
    term2 = -m_i * np.log(lambda_i)
    NL = 2 * np.sum(term1 + term2)
    return NL


def parab_min_3d(func, st_points=[[-2, 0, 2], [-2, 0, 2], [-2, 0, 2]], max_iterations=60, tolerance=1e-6):

    points_x = st_points[0]
    points_y = st_points[1]
    points_z = st_points[2]
    trajectory = []
    itera = 0
    new_y = min(points_y)
    new_z = min(points_z)

    while itera < max_iterations:
        new_x = 0.5 * (((points_x[2]**2 - points_x[1]**2) * func(points_x[0], new_y, new_z) + 
                        (points_x[0]**2 - points_x[2]**2) * func(points_x[1], new_y, new_z) + 
                        (points_x[1]**2 - points_x[0]**2) * func(points_x[2], new_y, new_z)) /
                       ((points_x[2] - points_x[1]) * func(points_x[0], new_y, new_z) + 
                        (points_x[0] - points_x[2]) * func(points_x[1], new_y, new_z) + 
                        (points_x[1] - points_x[0]) * func(points_x[2], new_y, new_z)))

        points_x.append(new_x)

        f_values = [func(p, new_y, new_z) for p in points_x]
        fmax_idx = np.argmax(f_values)
        del points_x[fmax_idx]

        trajectory.append([new_x, new_y, new_z])

        new_y = 0.5 * (((points_y[2]**2 - points_y[1]**2) * func(new_x, points_y[0], new_z) + 
                        (points_y[0]**2 - points_y[2]**2) * func(new_x, points_y[1], new_z) + 
                        (points_y[1]**2 - points_y[0]**2) * func(new_x, points_y[2], new_z)) /
                       ((points_y[2] - points_y[1]) * func(new_x, points_y[0], new_z) + 
                        (points_y[0] - points_y[2]) * func(new_x, points_y[1], new_z) + 
                        (points_y[1] - points_y[0]) * func(new_x, points_y[2], new_z)))

        points_y.append(new_y)

        f_values = [func(new_x, p, new_z) for p in points_y]
        fmax_idx = np.argmax(f_values)
        del points_y[fmax_idx]

        trajectory.append([new_x, new_y, new_z])

        new_z = 0.5 * (((points_z[2]**2 - points_z[1]**2) * func(new_x, new_y, points_z[0]) + 
                        (points_z[0]**2 - points_z[2]**2) * func(new_x, new_y, points_z[1]) + 
                        (points_z[1]**2 - points_z[0]**2) * func(new_x, new_y, points_z[2])) /
                       ((points_z[2] - points_z[1]) * func(new_x, new_y, points_z[0]) + 
                        (points_z[0] - points_z[2]) * func(new_x, new_y, points_z[1]) + 
                        (points_z[1] - points_z[0]) * func(new_x, new_y, points_z[2])))

        points_z.append(new_z)

        f_values = [func(new_x, new_y, p) for p in points_z]
        fmax_idx = np.argmax(f_values)
        del points_z[fmax_idx]

        trajectory.append([new_x, new_y, new_z])

        itera += 1

        if len(trajectory) > 1:
            delta_x = abs(trajectory[-1][0] - trajectory[-2][0])
            delta_y = abs(trajectory[-1][1] - trajectory[-2][1])
            delta_z = abs(trajectory[-1][2] - trajectory[-2][2])
            if delta_x < tolerance and delta_y < tolerance and delta_z < tolerance:
                print(f"Converged in {itera} iterations.")
                break

    x_min = min(points_x, key=lambda p: func(p, new_y, new_z))
    y_min = min(points_y, key=lambda p: func(new_x, p, new_z))
    z_min = min(points_z, key=lambda p: func(new_x, new_y, p))

    return [x_min, y_min, z_min], func(x_min, y_min, z_min), trajectory

def theta_err_3d(min_point, fmin, func, tolerance=1e-6, max_iter=1000):

    theta_min, mass_min, width_min = min_point

    def bisection_1d(a, b, fixed_values, vary_dim, fmin):

        iter_count = 0
        while iter_count < max_iter:
            c = (a + b) / 2.0
            if vary_dim == 'theta':
                fc = func(c, fixed_values[0], fixed_values[1]) - fmin - 1
            elif vary_dim == 'mass':
                fc = func(fixed_values[0], c, fixed_values[1]) - fmin - 1
            elif vary_dim == 'width':
                fc = func(fixed_values[0], fixed_values[1], c) - fmin - 1
            
            if abs(fc) < tolerance:
                return c
            if vary_dim == 'theta':
                if (func(a, fixed_values[0], fixed_values[1]) - fmin - 1) * fc < 0:
                    b = c
                else:
                    a = c
            elif vary_dim == 'mass':
                if (func(fixed_values[0], a, fixed_values[1]) - fmin - 1) * fc < 0:
                    b = c
                else:
                    a = c
            elif vary_dim == 'width':
                if (func(fixed_values[0], fixed_values[1], a) - fmin - 1) * fc < 0:
                    b = c
                else:
                    a = c
            iter_count += 1
        
        return (a + b) / 2.0

    theta_plus = bisection_1d(theta_min, theta_min + 0.1, (mass_min, width_min), 'theta', fmin)
    theta_minus = bisection_1d(theta_min, theta_min - 0.1, (mass_min, width_min), 'theta', fmin)
    mass_plus = bisection_1d(mass_min, mass_min + 0.1, (theta_min, width_min), 'mass', fmin)
    mass_minus = bisection_1d(mass_min, mass_min - 0.1, (theta_min, width_min), 'mass', fmin)
    width_plus = bisection_1d(width_min, width_min + 0.1, (theta_min, mass_min), 'width', fmin)
    width_minus = bisection_1d(width_min, width_min - 0.1, (theta_min, mass_min), 'width', fmin)

    return (theta_min-theta_minus, theta_plus-theta_min), (mass_min-mass_minus, mass_plus-mass_min), (width_min-width_minus, width_plus-width_min)

start_points = [[0.7, 0.8, 0.9], [2.21e-3, 2.25e-3, 2.3e-3], [0.02,0.07,0.1]]

result = parab_min_3d(func=NLL_3d, st_points=start_points, max_iterations=100)
min_point_P, min_value, trajectory = result

print(min_point_P, min_value, "Parabola")
print(theta_err_3d(min_point_P, min_value, NLL_3d), "Parabola err")

initial_point = [0.75, 2.2e-3, 0.06]
result = newton_method(
    func=NLL_3d, 
    initial_point=initial_point,
    bounds=bounds,
    tolerance=1e-8,
    max_iter=500
)

min_point_N, min_value_N, iterations, trajectory = result

bounds = [
    (0, 1),   
    (2e-3, 2.5e-3), 
    (0.04,0.08)    
]

print(min_point_N, min_value_N, "Newton")
print(theta_err_3d(min_point_N, min_value_N, NLL_3d), "Newton err")
#initial_point = [-2, -2]
result = quasi_newton_DFP(
    func=NLL_3d, 
    initial_point=initial_point,
    bounds=bounds,
    tolerance=1e-8,
    max_iter=500
)

min_point_QN, min_value_QN, iterations, trajectory = result

print(min_point_QN, min_value_QN, "Quasi-Newton")
print(theta_err_3d(min_point_QN, min_value_QN, NLL_3d), "Quasi-Newton err")

initial_point = [0.785, 2.22e-3, 0.0734]
best_point_4d, best_value_4d, trajectory_4d, iterations_4d, index_best = simulated_annealing_4d(
    func=NLL_3d,
    initial_point=initial_point,
    bounds=bounds,
    max_iter=3000,
    T0=1,
    cooling_rate=0.99
)

print(best_point_4d, best_value_4d, "SA")
print(theta_err_3d(best_point_4d, best_value_4d, NLL_3d), "SA err")



theta_l = np.linspace(0.7, 0.9, 100)
mass_l = np.linspace(0.002, 0.003, 100) 

theta_grid, mass_grid = np.meshgrid(theta_l, mass_l)

NLL_values = np.array([[NLL_3d(theta, mass) for theta, mass in zip(row_theta, row_mass)]
                       for row_theta, row_mass in zip(theta_grid, mass_grid)])


plt.figure(figsize=(10, 6))
contour = plt.contourf(theta_grid, mass_grid, NLL_values, levels=15, cmap='viridis')
plt.colorbar(contour)
theta_symmetry = np.pi / 4
plt.axvline(x=theta_symmetry, color='red', linestyle=':', linewidth=1.5, label=r'$\theta_{23} = \pi/4$')
plt.xlabel(r'$\theta_{23}$', fontsize = 14)
plt.ylabel(r'$\Delta m^2_{23}$', fontsize = 14)
plt.grid(alpha=0.3, linestyle='--')
plt.legend(fontsize=14)
plt.show()



#4d
def event_rate_4d(theta_v=0.87, mass_v=2.27e-3, width = 0.067, alpha = 0.745):
    E = np.linspace(0.025, 9.975, n_e)
    P = osc_prob(E=E, theta=theta_v, mass=mass_v)
    lambda_i = convolve_with_gaussian(energy, unoscillated_flux * P, width) * alpha * energy
    return lambda_i

alphas = 1000
alpha_l = np.linspace(1e-3,10,alphas)
def NLL_4d(theta_c=0.87, mass_c=2.27e-3, width = 0.067, alpha = 0.74):
    lambda_i = convolve_with_gaussian(energy, event_rate(theta_v = theta_c, mass_v = mass_c), width) * alpha * energy
    term1 = lambda_i
    term2 = -m_i * np.log(lambda_i)
    NL = 2 * np.sum(term1 + term2)
    return NL

NLL_list = [NLL_4d(alpha=alp) for alp in alpha_l]

plt.plot(alpha_l, NLL_list)
plt.xlabel('alpha')
plt.ylabel('NLL')
plt.title('NLL VS alpha')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()


lambda_values_2d = event_rate()
lambda_values_3d = event_rate_3d()
lambda_values_4d = event_rate_4d()


def chi_squared(observed, expected):
    chi2_corr = 0
    for i in range(len(observed)):
        chi2_corr += ((observed[i] - expected[i])**2 / expected[i])
    return chi2_corr

chi_squared_2d = chi_squared(m_i, lambda_values_2d)
chi_squared_3d = chi_squared(m_i, lambda_values_3d)
chi_squared_4d = chi_squared(m_i, lambda_values_4d)

dof_2d = len(bin_centers) -1
dof_3d = len(bin_centers) -1
dof_4d = len(bin_centers) -1

p_value_2d = chi2.sf(chi_squared_2d, dof_2d)
p_value_3d = chi2.sf(chi_squared_3d, dof_3d)
p_value_4d = chi2.sf(chi_squared_4d, dof_4d)

fig, ax = plt.subplots(figsize=(10, 6))

color_hist = 'purple'
m_hist = np.repeat(bin_centers, m_i.astype(int))
ax.hist(
    m_hist, bins=bin_edges, color=color_hist, edgecolor="black", align="mid", alpha=0.7,
    label="Observed events (oscillations)"
)

ax.plot(bin_centers, lambda_values_2d, label=r"$\lambda$ ($\theta_{23}$, $\Delta m_{23}^{2}$)", color='blue', lw=2)
ax.plot(bin_centers, lambda_values_3d, label=r"$\lambda$ ($\theta_{23}$, $\Delta m_{23}^{2}$, $\sigma$)", color='green', lw=2)
ax.plot(bin_centers, lambda_values_4d, label=r"$\lambda$ ($\theta_{23}$, $\Delta m_{23}^{2}$, $\sigma$, $\alpha$)", color='red', lw=2)

ax.text(0.8, 0.65, f"$\\chi^2$= {chi_squared_2d:.2f}, $p$= {p_value_2d:.2f} (2D)", 
        transform=ax.transAxes, fontsize=10, color='blue', ha='right')
ax.text(0.8, 0.60, f"$\\chi^2$= {chi_squared_3d:.2f}, $p$= {p_value_3d:.2f} (3D)", 
        transform=ax.transAxes, fontsize=10, color='green', ha='right')
ax.text(0.8, 0.55, f"$\\chi^2$= {chi_squared_4d:.2f}, $p$= {p_value_4d:.2f} (4D)", 
        transform=ax.transAxes, fontsize=10, color='red', ha='right')

ax.set_xlabel("Energy [GeV]", fontsize=14)
ax.set_ylabel(r"Observed $\nu_{\mu}$ Events / Expected $\lambda_{i}$ Events", fontsize=14)

ax.legend(fontsize=10, loc="upper right")
ax.grid(alpha=0.3, linestyle="--")
plt.show()



def parab_min_4d(func, st_points=[[-2, 0, 2], [-2, 0, 2], [-2, 0, 2], [-2, 0, 2]], max_iterations=60, tolerance=1e-6):

    points_x = st_points[0]
    points_y = st_points[1]
    points_z = st_points[2]
    points_w = st_points[3]
    trajectory = []
    itera = 0
    new_y = min(points_y)
    new_z = min(points_z)
    new_w = min(points_w)

    while itera < max_iterations:
        new_x = 0.5 * (((points_x[2]**2 - points_x[1]**2) * func(points_x[0], new_y, new_z, new_w) + 
                        (points_x[0]**2 - points_x[2]**2) * func(points_x[1], new_y, new_z, new_w) + 
                        (points_x[1]**2 - points_x[0]**2) * func(points_x[2], new_y, new_z, new_w)) /
                       ((points_x[2] - points_x[1]) * func(points_x[0], new_y, new_z, new_w) + 
                        (points_x[0] - points_x[2]) * func(points_x[1], new_y, new_z, new_w) + 
                        (points_x[1] - points_x[0]) * func(points_x[2], new_y, new_z, new_w)))

        points_x.append(new_x)

        f_values = [func(p, new_y, new_z, new_w) for p in points_x]
        fmax_idx = np.argmax(f_values)
        del points_x[fmax_idx]

        trajectory.append([new_x, new_y, new_z, new_w])

        new_y = 0.5 * (((points_y[2]**2 - points_y[1]**2) * func(new_x, points_y[0], new_z, new_w) + 
                        (points_y[0]**2 - points_y[2]**2) * func(new_x, points_y[1], new_z, new_w) + 
                        (points_y[1]**2 - points_y[0]**2) * func(new_x, points_y[2], new_z, new_w)) /
                       ((points_y[2] - points_y[1]) * func(new_x, points_y[0], new_z, new_w) + 
                        (points_y[0] - points_y[2]) * func(new_x, points_y[1], new_z, new_w) + 
                        (points_y[1] - points_y[0]) * func(new_x, points_y[2], new_z, new_w)))

        points_y.append(new_y)

        f_values = [func(new_x, p, new_z, new_w) for p in points_y]
        fmax_idx = np.argmax(f_values)
        del points_y[fmax_idx]

        trajectory.append([new_x, new_y, new_z, new_w])

        new_z = 0.5 * (((points_z[2]**2 - points_z[1]**2) * func(new_x, new_y, points_z[0], new_w) + 
                        (points_z[0]**2 - points_z[2]**2) * func(new_x, new_y, points_z[1], new_w) + 
                        (points_z[1]**2 - points_z[0]**2) * func(new_x, new_y, points_z[2], new_w)) /
                       ((points_z[2] - points_z[1]) * func(new_x, new_y, points_z[0], new_w) + 
                        (points_z[0] - points_z[2]) * func(new_x, new_y, points_z[1], new_w) + 
                        (points_z[1] - points_z[0]) * func(new_x, new_y, points_z[2], new_w)))

        points_z.append(new_z)

        f_values = [func(new_x, new_y, p, new_w) for p in points_z]
        fmax_idx = np.argmax(f_values)
        del points_z[fmax_idx]

        trajectory.append([new_x, new_y, new_z, new_w])

        new_w = 0.5 * (((points_w[2]**2 - points_w[1]**2) * func(new_x, new_y, new_z, points_w[0]) + 
                        (points_w[0]**2 - points_w[2]**2) * func(new_x, new_y, new_z, points_w[1]) + 
                        (points_w[1]**2 - points_w[0]**2) * func(new_x, new_y, new_z, points_w[2])) /
                       ((points_w[2] - points_w[1]) * func(new_x, new_y, new_z, points_w[0]) + 
                        (points_w[0] - points_w[2]) * func(new_x, new_y, new_z, points_w[1]) + 
                        (points_w[1] - points_w[0]) * func(new_x, new_y, new_z, points_w[2])))

        points_w.append(new_w)

        f_values = [func(new_x, new_y, new_z, p) for p in points_w]
        fmax_idx = np.argmax(f_values)
        del points_w[fmax_idx]

        trajectory.append([new_x, new_y, new_z, new_w])

        itera += 1

        if len(trajectory) > 1:
            delta_x = abs(trajectory[-1][0] - trajectory[-2][0])
            delta_y = abs(trajectory[-1][1] - trajectory[-2][1])
            delta_z = abs(trajectory[-1][2] - trajectory[-2][2])
            delta_w = abs(trajectory[-1][3] - trajectory[-2][3])
            if delta_x < tolerance and delta_y < tolerance and delta_z < tolerance and delta_w < tolerance:
                print(f"Converged in {itera} iterations.")
                break

    x_min = min(points_x, key=lambda p: func(p, new_y, new_z, new_w))
    y_min = min(points_y, key=lambda p: func(new_x, p, new_z, new_w))
    z_min = min(points_z, key=lambda p: func(new_x, new_y, p, new_w))
    w_min = min(points_w, key=lambda p: func(new_x, new_y, new_z, p))

    return [x_min, y_min, z_min, w_min], func(x_min, y_min, z_min, w_min), trajectory

def theta_err_4d(min_point, fmin, func, tolerance=1e-6, max_iter=10000):

    theta_min, mass_min, width_min, alpha_min = min_point

    def bisection_1d(a, b, fixed_values, vary_dim, fmin):
        iter_count = 0
        while iter_count < max_iter:
            c = (a + b) / 2.0
            if vary_dim == 'theta':
                fc = func(c, fixed_values[0], fixed_values[1], fixed_values[2]) - fmin - 1
            elif vary_dim == 'mass':
                fc = func(fixed_values[0], c, fixed_values[1], fixed_values[2]) - fmin - 1
            elif vary_dim == 'width':
                fc = func(fixed_values[0], fixed_values[1], c, fixed_values[2]) - fmin - 1
            elif vary_dim == 'alpha':
                fc = func(fixed_values[0], fixed_values[1], fixed_values[2], c) - fmin - 1

            if abs(fc) < tolerance:
                return c
            if vary_dim == 'theta':
                if (func(a, fixed_values[0], fixed_values[1], fixed_values[2]) - fmin - 1) * fc < 0:
                    b = c
                else:
                    a = c
            elif vary_dim == 'mass':
                if (func(fixed_values[0], a, fixed_values[1], fixed_values[2]) - fmin - 1) * fc < 0:
                    b = c
                else:
                    a = c
            elif vary_dim == 'width':
                if (func(fixed_values[0], fixed_values[1], a, fixed_values[2]) - fmin - 1) * fc < 0:
                    b = c
                else:
                    a = c
            elif vary_dim == 'alpha':
                if (func(fixed_values[0], fixed_values[1], fixed_values[2], a) - fmin - 1) * fc < 0:
                    b = c
                else:
                    a = c
            iter_count += 1

        return (a + b) / 2.0 


    theta_plus = bisection_1d(theta_min, theta_min + 0.1, (mass_min, width_min, alpha_min), 'theta', fmin)
    theta_minus = bisection_1d(theta_min, theta_min - 0.1, (mass_min, width_min, alpha_min), 'theta', fmin)

    mass_plus = bisection_1d(mass_min, mass_min + 0.1, (theta_min, width_min, alpha_min), 'mass', fmin)
    mass_minus = bisection_1d(mass_min, mass_min - 0.1, (theta_min, width_min, alpha_min), 'mass', fmin)

    width_plus = bisection_1d(width_min, width_min + 0.1, (theta_min, mass_min, alpha_min), 'width', fmin)
    width_minus = bisection_1d(width_min, width_min - 0.1, (theta_min, mass_min, alpha_min), 'width', fmin)

    alpha_plus = bisection_1d(alpha_min, alpha_min + 0.1, (theta_min, mass_min, width_min), 'alpha', fmin)
    alpha_minus = bisection_1d(alpha_min, alpha_min - 0.1, (theta_min, mass_min, width_min), 'alpha', fmin)

    return (theta_min-theta_minus, theta_plus-theta_min), (mass_min-mass_minus, mass_plus-mass_min), (width_min-width_minus, width_plus-width_min), (alpha_min-alpha_minus, alpha_plus-alpha_min)


start_points = [[0.85, 0.86, 0.9], [2.27e-3, 2.30e-3, 2.33e-3], [0.06,0.063,0.068], [0.73,0.75,0.77]]

result = parab_min_4d(func=NLL_4d, st_points=start_points, max_iterations=100)
min_point_P, min_value, trajectory = result
trajectory_P = np.array(trajectory[:10])
print(min_point_P, min_value, "Parabola")
print(theta_err_4d(min_point_P, min_value, NLL_4d), "Parabola err")

initial_point = [0.87, 2.2e-3, 0.06, 0.7]
result = newton_method(
    func=NLL_4d, 
    initial_point=initial_point,
    bounds=bounds,
    tolerance=1e-8,
    max_iter=500
)

min_point_N, min_value_N, iterations, trajectory = result
trajectory_N = np.array(trajectory)
bounds = [
    (0, 1),   
    (2e-3, 2.5e-3), 
    (0.04,0.08), 
    (0.5,1)   
]

print(min_point_N, min_value_N, "Newton")
print(theta_err_4d(min_point_N, min_value_N, NLL_4d), "Newton err")
#initial_point = [-2, -2]
result = quasi_newton_DFP(
    func=NLL_4d, 
    initial_point=initial_point,
    bounds=bounds,
    tolerance=1e-8,
    max_iter=500
)

min_point_QN, min_value_QN, iterations, trajectory = result
trajectory_QN = np.array(trajectory)

print(min_point_QN, min_value_QN, "Quasi-Newton")
print(theta_err_4d(min_point_QN, min_value_QN, NLL_4d), "Quasi-Newton err")

initial_point = [0.87, 2.2e-3, 0.06, 0.7]
best_point_4d, best_value_4d, trajectory_4d_SA, iterations_4d, index_best = simulated_annealing_4d(
    func=NLL_4d,
    initial_point=initial_point,
    bounds=bounds,
    max_iter=3000,
    T0=1,
    cooling_rate=0.99
)


print(best_point_4d, best_value_4d, "SA")
print(theta_err_4d(best_point_4d, best_value_4d, NLL_4d), "SA err")



theta_l = np.linspace(0.8, 1, 100)
mass_l = np.linspace(0.002, 0.0026, 100) 

theta_grid, mass_grid = np.meshgrid(theta_l, mass_l)

NLL_values = np.array([[NLL_4d(theta, mass) for theta, mass in zip(row_theta, row_mass)]
                       for row_theta, row_mass in zip(theta_grid, mass_grid)])


plt.figure(figsize=(10, 6))
contour = plt.contourf(theta_grid, mass_grid, NLL_values, levels=15, cmap='viridis')
plt.colorbar(contour)
theta_symmetry = np.pi / 4
plt.axvline(x=theta_symmetry, color='red', linestyle=':', linewidth=1.5, label=r'$\theta_{23} = \pi/4$')
plt.xlabel(r'$\theta_{23}$', fontsize = 14)
plt.ylabel(r'$\Delta m^2_{23}$', fontsize = 14)
plt.grid(alpha=0.3, linestyle='--')
plt.legend(fontsize=14)
plt.show()


fig = plt.figure(figsize=(6, 12))
gs = gridspec.GridSpec(2, 2, width_ratios=[1, 0.05], height_ratios=[1, 1], wspace=0.2, hspace=0.3)


ax1 = fig.add_subplot(gs[0, 0])
contour1 = ax1.contourf(theta_grid, mass_grid, NLL_values, levels=15, cmap="viridis")
ax1.plot(trajectory_QN[:, 0], trajectory_QN[:, 1], 'bo-', alpha = 0.5, label='Trajectory Quasi-Newton (DFP)')
ax1.scatter(min_point_QN[0], min_point_QN[1], color="blue", edgecolor="black", s=100, label="Minimum Quasi-Newton")
ax1.plot(trajectory_N[:, 0], trajectory_N[:, 1], 'go-', alpha = 0.5, label='Trajectory Newton')
ax1.scatter(min_point_N[0], min_point_N[1], color="green", edgecolor="black", s=100, label="Minimum Newton")
ax1.plot(trajectory_P[:, 0], trajectory_P[:, 1], 'ro-', alpha = 0.5, label='Trajectory Univariate')
ax1.scatter(min_point_P[0], min_point_P[1], color="red", edgecolor="black", s=100, label="Minimum Univariate")
ax1.set_xlabel(r"$\theta_{23}$", fontsize=14)
ax1.set_ylabel(r"$\Delta m_{23}^{2}$", fontsize=14)
ax1.legend(loc="upper right", fontsize=8)
ax1.set_title(r"Trajectory on $\theta_{23}$-$\Delta m_{23}^{2}$ Slice", fontsize=16)
ax1.grid(alpha=0.3, linestyle="--")


alpha_l = np.linspace(0.5, 1, 100)
width_l = np.linspace(0.04, 0.1, 100) 

theta_grid, mass_grid = np.meshgrid(width_l, alpha_l)

NLL_values = np.array([[NLL_4d(width=theta, alpha=mass) for theta, mass in zip(row_theta, row_mass)]
                       for row_theta, row_mass in zip(theta_grid, mass_grid)])



ax2 = fig.add_subplot(gs[1, 0])
contour2 = ax2.contourf(theta_grid, mass_grid, NLL_values, levels=15, cmap="viridis")
ax2.plot(trajectory_QN[:, 2], trajectory_QN[:, 3], 'bo-', alpha=0.5, label='Trajectory Quasi-Newton (DFP)')
ax2.scatter(min_point_QN[2], min_point_QN[3], color="blue", edgecolor="black", s=100, label="Minimum Quasi-Newton")
ax2.plot(trajectory_N[:, 2], trajectory_N[:, 3], 'go-', alpha=0.5, label='Trajectory Newton')
ax2.scatter(min_point_N[2], min_point_N[3], color="green", edgecolor="black", s=100, label="Minimum Newton")
ax2.plot(trajectory_P[:, 2], trajectory_P[:, 3], 'ro-', alpha=0.5, label='Trajectory Univariate')
ax2.scatter(min_point_P[2], min_point_P[3], color="red", edgecolor="black", s=100, label="Minimum Univariate")
ax2.set_xlabel(r"$\sigma$", fontsize=14)
ax2.set_ylabel(r"$\alpha$", fontsize=14)
ax2.legend(loc="lower right", fontsize=8)
ax2.set_title(r"Trajectory on $\sigma$-$\alpha$ Slice", fontsize=16)
ax2.grid(alpha=0.3, linestyle="--")

cbar_ax1 = fig.add_subplot(gs[0, 1])
fig.colorbar(contour1, cax=cbar_ax1, label=r"$\theta_{23}$-$\Delta m_{23}^{2}$ Slice Value")
cbar_ax2 = fig.add_subplot(gs[1, 1])
fig.colorbar(contour2, cax=cbar_ax2, label=r"$\sigma$-$\alpha$ Slice")
plt.show()