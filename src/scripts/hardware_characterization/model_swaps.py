# model_swaps.py
'''
Parses outputs from saleae for model_swaps.cc runs.
Take note of exepcted column names in saleae logic2 channels

Digital
    CH0:    Inference
    CH1:    Switching
Analog
    CH2:    V_BEFORE_SHUNT
    CH3:    V_AFTER_SHUNT
    CH4    VSYS

Some alpha values are split up since it can be hard to fit lots of models onto
the Coral Dev Board in one go!
'''
import os, json
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from pathlib import Path


SHUNT_RESISTANCE = 0.2  # Ohms
BASE_DIR = "/home/jackr/Downloads/ModelSwaps" # change for whatever yours is!
OUTPUT_FILE = "model_switching_results.json"

# Map physical directory names to the final JSON key and the subset of depths they contain
RUN_CONFIG = {
    "A25": {"alpha_key": "A25", "depths": ["02", "04", "06", "08", "10", "12"]},
    "A50": {"alpha_key": "A50", "depths": ["02", "04", "06", "08", "10", "12"]},
    "A75": {"alpha_key": "A75", "depths": ["02", "04", "06", "08", "10", "12"]},
    "A100": {"alpha_key": "A100", "depths": ["02", "04", "06", "08", "10", "12"]},
    # Split runs - rename the dictionary keys to match your actual folder names
    "A125_1": {"alpha_key": "A125", "depths": ["02", "04", "06"]},
    "A125_2": {"alpha_key": "A125", "depths": ["08", "10", "12"]},
    "A150_1": {"alpha_key": "A150", "depths": ["02", "04", "06"]},
    "A150_2": {"alpha_key": "A150", "depths": ["08", "10", "12"]},
}

def plot_hardware_cluster(filename="hardware_cluster.pdf", output_dir="."):
    # Enforce global serif font layout for native LaTeX integration
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })

    # Hardcoded input data
    devices = ["Moog Cascade", "Google Coral", "NVIDIA 5090"]
    tops = np.array([2, 4, 3350])
    watts = np.array([25, 2, 600])

    x = np.arange(len(devices))
    group_width = 0.65
    width = group_width / 2

    # Pulling colors from the requested magma_r map
    cmap = plt.get_cmap('magma_r')
    color_tops = cmap(0.3)  # Lighter/warmer
    color_watts = cmap(0.7) # Darker/cooler

    # Sized (4.5 x 3) to fit cleanly in a slide's quadrant
    fig, ax = plt.subplots(figsize=(4.5, 3))

    # Plotting the clustered bars
    bars_tops = ax.bar(x - width/2, tops, width, label='Compute (TOPS)', 
                       color=color_tops, edgecolor='#333333', linewidth=0.5)
    bars_watts = ax.bar(x + width/2, watts, width, label='Power (W)', 
                        color=color_watts, edgecolor='#333333', linewidth=0.5)

    # Log scale is required so the 3350 doesn't crush the 2 and 4 values
    ax.set_yscale('log')

    # Add horizontal labels on top of the bars
    # Using a multiplicative offset (height * 1.25) instead of additive due to log scale
    for bar in bars_tops:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height * 1.25, 
                f"{int(height)}", ha='center', va='bottom', fontsize=9, rotation=0)

    for bar in bars_watts:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height * 1.25, 
                f"{int(height)}", ha='center', va='bottom', fontsize=9, rotation=0)

    # Styling and typography adjustments
    ax.set_ylabel("Value (Log Scale)", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(devices, fontsize=10)
    
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    # Headroom to ensure the top label on the 3350 bar isn't cut off
    ax.set_ylim(0.5, 30000)

    # Clean legend placement
    ax.legend(loc='upper left', fontsize=9, frameon=False, ncol=2)

    # Save logic matching your example
    pdf_filename = Path(filename).with_suffix('.pdf')
    output_path = Path(output_dir) / pdf_filename
    
    plt.tight_layout()
    # transparent=True allows the dark mode slide background to show through if converted to png/svg
    plt.savefig(output_path, format='pdf', bbox_inches="tight", transparent=True) 
    print(f"[PLOT] Saved {output_path}")
    plt.close(fig)

def plot_switching_metrics(
    switching_json="model_switching_results.json", 
    inference_json="src/data/modeldata/compiled_characterization.json", 
    filename="switching_factors_prod.pdf", 
    output_dir=".", 
    show_values=True
):
    # Enforce global serif font layout for native LaTeX integration
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })

    # 1. Load both JSON datasets
    with open(switching_json, 'r') as f:
        switching_data = json.load(f)
        
    with open(inference_json, 'r') as f:
        inference_list = json.load(f)

    if not switching_data or not inference_list:
        print("One or more JSON files are empty or missing.")
        return

    # 2. Build a quick lookup dictionary for inference times
    # Maps "Grid A1.0 D02" -> 12.232
    inference_lookup = {}
    for item in inference_list:
        if "Grid" in item.get("Model name", ""):
            inference_lookup[item["Model name"]] = item.get("Measured Inference Time (ms)", 0)

    # 3. Extract and sort Alphas and Depths
    alphas = sorted(list(switching_data.keys()), key=lambda x: int(x.replace('A', '')))
    sample_alpha = switching_data[alphas[0]]
    depth_keys = sorted(list(sample_alpha.keys()), key=lambda x: int(x.split('_')[1]))
    depths = [d.split('_')[1] for d in depth_keys]

    x = np.arange(len(alphas))  
    group_width = 0.9 
    width = group_width / len(depths)   

    cmap = plt.get_cmap('magma_r') 
    colors = cmap(np.linspace(0.2, 0.8, len(depths)))

    # Sized for a single-column paper layout
    fig, axes = plt.subplots(nrows=2, ncols=1, sharex=True, figsize=(3.5, 3.5), gridspec_kw={'hspace': 0.15})

    def plot_group_row(ax_idx, metric_type, ylabel, ylim_top=None):
        ax = axes[ax_idx]
        max_height = 0
        
        for i, depth_key in enumerate(depth_keys):
            heights = []
            for alpha in alphas:
                # Get switching time
                sw_time_s = switching_data.get(alpha, {}).get(depth_key, {}).get("switching_time_s", 0)
                
                if metric_type == "time":
                    val = sw_time_s
                elif metric_type == "factor":
                    # Reconstruct the string: 'A100' -> 1.0, 'depth_02' -> 'D02'
                    alpha_num = int(alpha.replace('A', '')) / 100.0
                    alpha_str = str(alpha_num) # e.g., 1.0, 0.25, 1.5
                    depth_str = depth_key.replace('depth_', 'D')
                    model_name = f"Grid A{alpha_str} {depth_str}"
                    
                    inf_time_ms = inference_lookup.get(model_name, 0)
                    
                    # Factor = (Switching time in ms) / (Inference time in ms)
                    if inf_time_ms > 0 and sw_time_s > 0:
                        val = (sw_time_s * 1000) / inf_time_ms
                    else:
                        val = 0
                
                heights.append(val)
            
            max_height = max(max_height, max(heights) if heights else 0)
            offset = (i - len(depths)/2) * width + width/2
            
            label = f'Depth {depths[i]}' if ax_idx == 0 else ""
            ax.bar(x + offset, heights, width, label=label, color=colors[i], edgecolor='#333333', linewidth=0.5)
            
            if show_values:
                for j, h in enumerate(heights):
                    if h > 0:
                        # For the factor, showing whole integers looks cleaner. 
                        # If plotting time, 2 decimal places is better.
                        label_fmt = f"{int(h)}" if metric_type == "factor" else f"{h:.2f}"
                        ax.text(x[j] + offset, h * 1.05, label_fmt, 
                                ha='center', va='bottom', fontsize=5, rotation=90)

        # Paper-ready typography
        ax.set_ylabel(ylabel, fontsize=11)
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        if ylim_top: 
            ax.set_ylim(0, ylim_top)
        else: 
            headroom = 1.35 if show_values else 1.1
            ax.set_ylim(0, max_height * headroom)

    # Plot Top Row: Switching Time (s)
    plot_group_row(0, "time", "Time (s)")
    axes[0].legend(loc='upper center', bbox_to_anchor=(0.5, 1.25), fontsize=9, ncol=len(depths), frameon=False)
    
    # Plot Bottom Row: Switching Cost Factor (Multiplier)
    plot_group_row(1, "factor", "Cost Factor (x)")

    # X-axis formatting
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{float(a.replace('A', ''))/100:.2f}" for a in alphas], fontsize=10)
    axes[1].set_xlabel(r"Width Multiplier ($\alpha$)", fontsize=11)

    pdf_filename = Path(filename).with_suffix('.pdf')
    output_path = Path(output_dir) / pdf_filename
    
    plt.tight_layout()
    plt.savefig(output_path, format='pdf', bbox_inches="tight")
    print(f"[PLOT] Saved {output_path}")
    plt.close(fig)

def process_sweeps():
    results = {}

    for dir_name, config in RUN_CONFIG.items():
        alpha_key = config["alpha_key"]
        expected_depths = config["depths"]
        dir_path = os.path.join(BASE_DIR, dir_name)
        
        if not os.path.isdir(dir_path):
            print(f"Skipping {dir_name} - Directory not found.")
            continue
            
        digital_path = os.path.join(dir_path, "digital.csv")
        analog_path = os.path.join(dir_path, "analog.csv")
        
        if not (os.path.exists(digital_path) and os.path.exists(analog_path)):
            print(f"Skipping {dir_name} - Missing CSVs.")
            continue
            
        print(f"Processing {dir_name} (Mapping to {alpha_key})...")
        
        #  logic analyzer data
        digital_df = pd.read_csv(digital_path)
        analog_df = pd.read_csv(analog_path)
        
        # Find edges
        switching_state = digital_df['Switching'].astype(int)
        edges = switching_state.diff()
        starts = digital_df.loc[edges == 1, 'Time [s]'].values
        ends = digital_df.loc[edges == -1, 'Time [s]'].values
        
        if switching_state.iloc[0] == 1:
            starts = np.insert(starts, 0, digital_df['Time [s]'].iloc[0])
        if switching_state.iloc[-1] == 1:
            ends = np.append(ends, digital_df['Time [s]'].iloc[-1])
            
        min_len = min(len(starts), len(ends))
        starts = starts[:min_len]
        ends = ends[:min_len]

        # Software Debounce
        MIN_PULSE_DURATION_S = 0.001 
        durations = ends - starts
        valid_pulse_mask = durations > MIN_PULSE_DURATION_S
        
        clean_starts = starts[valid_pulse_mask]
        clean_ends = ends[valid_pulse_mask]
        
        # Mask out the 1-second sleep bug - should be every other high duration (starting with the clean signal off the boot)
        valid_starts = clean_starts[0::2]
        valid_ends = clean_ends[0::2]
        
        # Ensure the alpha key exists 
        if alpha_key not in results:
            results[alpha_key] = {}
            
        # analog
        for i, (t_start, t_end) in enumerate(zip(valid_starts, valid_ends)):
            if i >= len(expected_depths):
                print(f"  Warning: Found more switching pulses than expected depths in {dir_name}.")
                break
                
            depth = expected_depths[i]
            
            mask = (analog_df['Time [s]'] >= t_start) & (analog_df['Time [s]'] <= t_end)
            analog_slice = analog_df[mask].copy()
            
            if analog_slice.empty:
                print(f"  Warning: No analog data found for {dir_name} depth {depth}.")
                continue
                
            analog_slice['dt'] = analog_slice['Time [s]'].diff().fillna(0)
            analog_slice['V_drop'] = analog_slice['V_BEFORE_SHUNT'] - analog_slice['V_AFTER_SHUNT']
            analog_slice['Current'] = analog_slice['V_drop'] / SHUNT_RESISTANCE
            analog_slice['Power'] = analog_slice['VSYS'] * analog_slice['Current']
            
            energy_j = (analog_slice['Power'] * analog_slice['dt']).sum()
            avg_power_w = analog_slice['Power'].mean()
            duration_s = t_end - t_start
            
            # Stitch directly into the shared alpha key
            results[alpha_key][f"depth_{depth}"] = {
                "switching_time_s": float(duration_s),
                "avg_power_W": float(avg_power_w),
                "energy_J": float(energy_j)
            }

    with open(OUTPUT_FILE, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nExtraction complete. Results saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    plot_hardware_cluster()
    #plot_switching_metrics()
    #process_sweeps()