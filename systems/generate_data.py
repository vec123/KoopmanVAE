import os
import argparse
from dotenv import load_dotenv
import glob
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from registry import SYSTEM_REGISTRY
from simulators import simulate_euler_maruyama

load_dotenv()

# Used when DATASET_FOLDER is not set (same default as main.py)
DEFAULT_DATASET_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "None")

def run(target_systems=None, n_traj=None, plots=True, overwrite=False):
    """
    Generates trajectory data and plots for specified systems.
    If target_systems is None, generates data for all systems in the registry.
    If n_traj is None, uses the system's own "n_traj" from the registry (default 10).
    """
    base_dir = os.getenv("DATASET_FOLDER") or DEFAULT_DATASET_FOLDER
    os.makedirs(f"{base_dir}/csv", exist_ok=True)
    os.makedirs(f"{base_dir}/plots", exist_ok=True)

    # Filter registry based on targets
    if target_systems:
        active_systems = {k: v for k, v in SYSTEM_REGISTRY.items() if k in target_systems}
        if not active_systems:
            print(f"Error: None of the requested systems {target_systems} found in registry.")
            return
    else:
        active_systems = SYSTEM_REGISTRY

    print(f"Generating data for {len(active_systems)} systems: {list(active_systems.keys())}")

    for name, data in active_systems.items():
        # Using sys_obj to avoid conflict with 'sys' module for CLI args
        sys_obj = data["instance"]
        cfg = data["config"]
        sys_obj.u_scale = cfg["u_scale"]

        sys_csv_dir = f"{base_dir}/csv/{name}"
        sys_plot_dir = f"{base_dir}/plots/{name}"
        if os.path.isdir(sys_csv_dir) and os.listdir(sys_csv_dir) and not overwrite:
            print(f" -> Skipping {name}: {sys_csv_dir} already has data (use --overwrite)")
            continue

        print(f" -> Processing {name}...")

        #  Simulate: Returns X (N_traj, T, D_obs), U (N_traj, T, D_control)
        try:
            X, U = simulate_euler_maruyama(
                sys_obj, 
                n_traj=n_traj or cfg.get("n_traj", 10), 
                seq_len=cfg["seq_len"], 
                dt=cfg["dt"], 
                substeps=cfg["substeps"],
                u_time_scale=cfg.get("u_time_scale", (0.0, 0.0))
            )
        except Exception as e:
            print(f"    [ERROR] Simulation failed for {name}: {e}")
            continue

        # Prepare directory structure
        os.makedirs(sys_csv_dir, exist_ok=True)
        os.makedirs(sys_plot_dir, exist_ok=True)
        for old in glob.glob(f"{sys_csv_dir}/traj_*.csv") + glob.glob(f"{sys_plot_dir}/traj_*.png"):
            os.remove(old)  # only reached with --overwrite; avoids mixing old and new trajectories

        n_sim, t_steps, d_obs = X.shape
        d_control = U.shape[2]
        
        # Define labels for CSV
        u_labels = [f"u_{j}" for j in range(d_control)]
        cols = ["time"] + sys_obj.labels + u_labels

        #Summary plot (overlapping first state of all trajectories)
        #fig_sum, ax_sum = plt.subplots(figsize=(12, 6))

        for i in range(n_sim):
            times = np.arange(t_steps) * cfg["dt"]
            
            # --- Save Individual CSV ---
            traj_matrix = np.hstack([times.reshape(-1, 1), X[i], U[i]])
            df_traj = pd.DataFrame(traj_matrix, columns=cols)
            df_traj.to_csv(f"{sys_csv_dir}/traj_{i:02d}.csv", index=False)
            if not plots:
                continue

            # --- Individual Plot (Stacked Subplots per Trajectory) ---
            # Rows = Number of observations + 1 for control
            n_rows = d_obs + 1
            fig_ind, axes = plt.subplots(n_rows, 1, figsize=(10, 2.2 * n_rows), sharex=True)
            
            # Handle case where n_rows is 1 (though unlikely here)
            if n_rows == 1: axes = [axes]

            # Plot each Observation/State dimension
            for d in range(d_obs):
                axes[d].plot(times, X[i, :, d], color='steelblue', lw=1.5)
                axes[d].set_ylabel(sys_obj.labels[d])
                axes[d].grid(True, alpha=0.3)

            # Plot Controls (as a step function)
            for j in range(d_control):
                axes[-1].step(times, U[i, :, j], where='post', label=u_labels[j], alpha=0.8, color='crimson')
            
            axes[-1].set_ylabel("Control (u)")
            axes[-1].set_xlabel("Time (s)")
            axes[-1].grid(True, alpha=0.3)
            if d_control > 1:
                axes[-1].legend(loc='upper right', fontsize='x-small')

            plt.suptitle(f"SYSTEM: {name.upper()} | TRAJECTORY: {i:02d}", fontsize=14, fontweight='bold')
            plt.tight_layout(rect=[0, 0.03, 1, 0.97])
            fig_ind.savefig(f"{sys_plot_dir}/traj_{i:02d}.png")
            plt.close(fig_ind)

            # --- Add to Overlap Summary ---
            #ax_sum.plot(times, X[i, :, 0], alpha=0.4)

        # Finalize and save the summary plot
        #ax_sum.set_title(f"Comparison: {name} (Primary Dimension: {sys_obj.labels[0]})")
        #ax_sum.set_xlabel("Time (s)")
        #ax_sum.set_ylabel(sys_obj.labels[0])
        #ax_sum.grid(True, alpha=0.3)
        #fig_sum.savefig(f"{base_dir}/plots/{name}_SUMMARY_OVERLAP.png")
        #plt.close(fig_sum)

    print(f"\nDone. All files and plots are in {base_dir}")

if __name__ == "__main__":
    # Usage: python systems/generate_data.py lorenz_dt_0.1_few coupled_oscillators
    parser = argparse.ArgumentParser(description="Simulate registered systems and save them as CSV.")
    parser.add_argument("systems", nargs="+", choices=list(SYSTEM_REGISTRY), metavar="system",
                        help="one or more of: " + ", ".join(SYSTEM_REGISTRY))
    parser.add_argument("--n-traj", type=int, default=None, help="default: the registry value")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="replace existing data of these systems")
    args = parser.parse_args()

    np.random.seed(args.seed)
    run(args.systems, n_traj=args.n_traj, plots=not args.no_plots, overwrite=args.overwrite)
