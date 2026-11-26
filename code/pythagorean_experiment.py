import csv
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

G = 1.0
masses = np.array([3.0, 4.0, 5.0])
initial_positions = np.array([[1.0, 3.0], [-2.0, -1.0], [1.0, -1.0]])
initial_velocities = np.zeros((3, 2))
start_time = 0.0
end_time = 70.0
sample_count = 7001
max_step = 0.01
relative_tolerance = 1e-12
absolute_tolerance = 1e-14


def equations_of_motion(time, state):
    positions = state[:6].reshape(3, 2)
    velocities = state[6:].reshape(3, 2)
    accelerations = np.zeros((3, 2))

    for i in range(3):
        for j in range(3):
            if i != j:
                displacement = positions[j] - positions[i]
                distance_squared = np.dot(displacement, displacement)
                if distance_squared < 1e-28:
                    raise FloatingPointError("Singular close encounter.")
                accelerations[i] += (
                    G * masses[j] * displacement / distance_squared**1.5
                )

    return np.concatenate((velocities.ravel(), accelerations.ravel()))


def total_energy(state):
    positions = state[:6].reshape(3, 2)
    velocities = state[6:].reshape(3, 2)
    kinetic = 0.5 * np.sum(masses[:, None] * velocities**2)
    potential = 0.0

    for i in range(3):
        for j in range(i + 1, 3):
            distance = np.linalg.norm(positions[i] - positions[j])
            if distance < 1e-14:
                raise FloatingPointError("Energy is singular at collision.")
            potential -= G * masses[i] * masses[j] / distance

    return kinetic + potential


def main():
    initial_state = np.concatenate((
        initial_positions.ravel(),
        initial_velocities.ravel()
    ))
    times = np.linspace(start_time, end_time, sample_count)

    solution = solve_ivp(
        equations_of_motion,
        (start_time, end_time),
        initial_state,
        method="DOP853",
        t_eval=times,
        rtol=relative_tolerance,
        atol=absolute_tolerance,
        max_step=max_step
    )

    if not solution.success:
        raise RuntimeError(solution.message)
    if solution.y.shape[1] != sample_count:
        raise RuntimeError("The solver returned an incomplete solution.")

    states = solution.y.T
    positions = states[:, :6].reshape(sample_count, 3, 2)
    energies = np.array([total_energy(state) for state in states])
    initial_energy = energies[0]
    relative_energy_error = np.abs((energies - initial_energy) / initial_energy)

    separations = {
        "r12": np.linalg.norm(positions[:, 0] - positions[:, 1], axis=1),
        "r13": np.linalg.norm(positions[:, 0] - positions[:, 2], axis=1),
        "r23": np.linalg.norm(positions[:, 1] - positions[:, 2], axis=1)
    }

    output_dir = Path(__file__).resolve().parent / (
        "pythagorean_output_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output_dir.mkdir()

    fig, ax = plt.subplots(figsize=(8, 7))
    for i in range(3):
        ax.plot(
            positions[:, i, 0],
            positions[:, i, 1],
            label=f"Body {i + 1} (mass {masses[i]:g})"
        )
        ax.scatter(initial_positions[i, 0], initial_positions[i, 1], s=28)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Pythagorean Three-Body Trajectories")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "pythagorean_trajectory.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogy(times, np.maximum(relative_energy_error, np.finfo(float).tiny))
    ax.set_xlabel("Time")
    ax.set_ylabel("Absolute relative energy error")
    ax.set_title("Pythagorean Three-Body Energy Error")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "pythagorean_energy_error.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, values in separations.items():
        ax.plot(times, values, label=label)
    ax.set_xlabel("Time")
    ax.set_ylabel("Pairwise separation")
    ax.set_title("Pythagorean Three-Body Pairwise Separations")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "pythagorean_pairwise_separation.png", dpi=300)
    plt.close(fig)

    result_data = np.column_stack((
        times,
        positions.reshape(sample_count, 6),
        states[:, 6:],
        energies,
        relative_energy_error,
        separations["r12"],
        separations["r13"],
        separations["r23"]
    ))
    result_header = (
        "time,x1,y1,x2,y2,x3,y3,vx1,vy1,vx2,vy2,vx3,vy3,"
        "total_energy,relative_energy_error,r12,r13,r23"
    )
    np.savetxt(
        output_dir / "pythagorean_results.csv",
        result_data,
        delimiter=",",
        header=result_header,
        comments="",
        fmt="%.12e"
    )

    energy_data = np.column_stack((times, energies, relative_energy_error))
    np.savetxt(
        output_dir / "pythagorean_energy_error.csv",
        energy_data,
        delimiter=",",
        header="time,total_energy,absolute_relative_energy_error",
        comments="",
        fmt="%.12e"
    )

    summary = {
        "method": "DOP853",
        "G": G,
        "masses": "3, 4, 5",
        "initial_positions": "(1,3), (-2,-1), (1,-1)",
        "initial_velocities": "all zero",
        "start_time": start_time,
        "end_time": end_time,
        "sample_count": sample_count,
        "maximum_step": max_step,
        "relative_tolerance": relative_tolerance,
        "absolute_tolerance": absolute_tolerance,
        "initial_total_energy": initial_energy,
        "final_total_energy": energies[-1],
        "maximum_sampled_relative_energy_error": np.max(relative_energy_error),
        "minimum_r12": np.min(separations["r12"]),
        "minimum_r13": np.min(separations["r13"]),
        "minimum_r23": np.min(separations["r23"]),
        "function_evaluations": solution.nfev
    }
    with open(output_dir / "pythagorean_summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["quantity", "value"])
        writer.writerows(summary.items())

    print("Integration completed.")
    print(f"Maximum sampled relative energy error: {np.max(relative_energy_error):.6e}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
