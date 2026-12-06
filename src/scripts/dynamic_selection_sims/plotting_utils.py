## plotting_utils.py

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

def set_plot_style():
    plt.rcdefaults()  # reset any cached state before applying overrides
    plt.rcParams.update({
        # serif text for LaTeX papers; the per-plot serif updates that precede set_plot_style() calls were
        # being reset by rcdefaults() above, so the family is set here
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 7,
        'axes.titlesize': 9,
        'axes.labelsize': 7,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 6,
        'lines.linewidth': 1.5,
        'figure.titlesize': 9,
        'figure.titleweight': 'bold'
    })

def _get_model_colors(model_names):
    # defines states that shouldn't get a magma color
    non_compute = ['idle', 'recharge', 'blind', 'blocked', 'switching', 'Idle', 'RECHARGE', 'Blind', 'BLOCKED']
    
    # assigns consistent colors to models using magma
    unique_models = [m for m in dict.fromkeys(model_names) if m not in non_compute]
    
    # Sort alphabetically as a proxy for model size/complexity
    unique_models.sort()
    
    cmap = plt.get_cmap('magma')
    color_dict = {}
    
    # Set all non-compute states to a distinct dark gray
    for m in non_compute:
        color_dict[m] = '#707070' 
        
    n_models = len(unique_models)
    for idx, m in enumerate(unique_models):
        if n_models == 1:
            val = 0.5
        else:
            # Scale from 0.2 to 0.8 to avoid pure black (invisible) or pure white
            val = 0.2 + (0.6 * idx / (n_models - 1))
        color_dict[m] = cmap(val)
        
    return color_dict

def _plot_segmented_line(ax, t, y, categories, color_dict, ylabel="cumulative yield"):
    start_idx = 0
    seen_labels = set()
    handles, labels = [], []
    non_compute = ['idle', 'recharge', 'blind', 'blocked', 'switching', 'Idle', 'RECHARGE', 'Blind', 'BLOCKED']
    
    for i in range(1, len(categories)):
        if categories[i] != categories[i-1] or i == len(categories) - 1:
            end_idx = i + 1 if i < len(categories) - 1 else i + 1
            current_cat = categories[start_idx]
            
            label = None
            # Only add to legend if it's a real model we haven't seen yet
            if current_cat not in seen_labels and current_cat not in non_compute:
                label = current_cat
                seen_labels.add(current_cat)
                
            # Thinned out linewidth for single-column width
            line, = ax.plot(t[start_idx:end_idx], y[start_idx:end_idx], 
                    color=color_dict[current_cat], linewidth=1.5, label=label)
            
            if label:
                handles.append(line)
                labels.append(label)
                
            start_idx = i
            
    ax.set_ylabel(ylabel)
    
    return handles, labels

def plot_energy(logs, naive_states, case_name, cfg, output_dir, 
                plot_accuracy_baseline=False, 
                plot_efficiency_baseline=False, 
                plot_throughput_baseline=False,
                plot_true_naive_baseline=False,
                plot_cheapest_baseline=False,
                plot_fastest_baseline=False):
    """
    Plots a single-pane energy management trace for a mission, comparing 
    dynamic model swapping against static baselines. Formatted for single-column.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path
    
    # Enforce global serif font layout for native LaTeX integration
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })
    
    set_plot_style()
    t_plot = np.array(logs['time_rel'])
    
    # Single, condensed subplot for a column-width layout
    fig, ax = plt.subplots(figsize=(3.5, 4.5)) 

    baseline_colors = {
        'True_Naive': 'tab:gray',
        'High_Accuracy': 'tab:blue', 
        'High_Throughput': 'tab:green',
        'High_Efficiency': 'tab:olive',
        'Cheapest': 'tab:purple',
        'Fastest': 'tab:red'
    }
    
    
    color_dict = _get_model_colors(logs['model_name'])
    
    # dynamic
    handles_batt, labels_batt = _plot_segmented_line(ax, t_plot, logs['battery_wh'], logs['model_name'], color_dict, ylabel="Battery (Wh)")
    
    # baselines
    if plot_true_naive_baseline and 'True_Naive' in naive_states:
        line, = ax.plot(t_plot, naive_states['True_Naive']['logs_battery_wh'], 
                color=baseline_colors['True_Naive'],  alpha=0.5, linewidth=1.5, label='Batt (True Naive)')
        handles_batt.append(line)
        labels_batt.append('Batt (True Naive)')
                
    if plot_accuracy_baseline and 'High_Accuracy' in naive_states:
        line, = ax.plot(t_plot, naive_states['High_Accuracy']['logs_battery_wh'], 
                color=baseline_colors['High_Accuracy'],  alpha=0.5, linewidth=1.5, label='Batt (High Acc)')
        handles_batt.append(line)
        labels_batt.append('Batt (High Acc)')
        
    if plot_throughput_baseline and 'High_Throughput' in naive_states:
        line, = ax.plot(t_plot, naive_states['High_Throughput']['logs_battery_wh'], 
                color=baseline_colors['High_Throughput'], alpha=0.5, linewidth=1.5, label='Batt (High Thr)')
        handles_batt.append(line)
        labels_batt.append('Batt (High Thr)')
        
    if plot_efficiency_baseline and 'High_Efficiency' in naive_states:
        line, = ax.plot(t_plot, naive_states['High_Efficiency']['logs_battery_wh'], 
                color=baseline_colors['High_Efficiency'], alpha=0.5, linewidth=1.5, label='Batt (High Eff)')
        handles_batt.append(line)
        labels_batt.append('Batt (High Eff)')

    if plot_cheapest_baseline and 'Cheapest' in naive_states:
        line, = ax.plot(t_plot, naive_states['Cheapest']['logs_battery_wh'], 
                color=baseline_colors['Cheapest'], alpha=0.5, linewidth=1.5, label='Batt (Max Inf/J)')
        handles_batt.append(line)
        labels_batt.append('Batt (Max Inf/J)')

    if plot_fastest_baseline and 'Fastest' in naive_states:
        line, = ax.plot(t_plot, naive_states['Cheapest']['logs_battery_wh'], 
                color=baseline_colors['Cheapest'], alpha=0.5, linewidth=1.5, label='Batt (Max Inf/s)')
        handles_batt.append(line)
        labels_batt.append('Batt (Max Inf/s)')

    # System Thresholds
    line_lock = ax.axhline(cfg['battery_capacity_wh']*cfg['compute_disable_pct'], color='tab:red', linestyle=':', linewidth=1.0, label='Lock Limit')
    line_resume = ax.axhline(cfg['battery_capacity_wh']*cfg['compute_enable_pct'], color='tab:green', linestyle=':', linewidth=1.0, label='Resume Limit')
    
    # Sunlight Fill
    lit = np.array(logs['is_lit'])
    fill_sun = ax.fill_between(t_plot, 0, 1, where=(lit > 0.5), transform=ax.get_xaxis_transform(), 
                    color='gold', alpha=0.15, label='Sunlight')
    
    # Paper-ready styling updates
    ax.set_xlabel('Mission Time (s)', fontsize=12)
    ax.set_ylabel('Battery (Wh)', fontsize=12)
    ax.tick_params(axis='both', labelsize=10)
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    unique_labels = []
    unique_handles = []
    
    all_raw_handles = handles_batt + [line_lock, line_resume, fill_sun]
    all_raw_labels = labels_batt + ['Lock Limit', 'Resume Limit', 'Sunlight']
    
    for h, l in zip(all_raw_handles, all_raw_labels):
        if l not in unique_labels:
            unique_labels.append(l)
            unique_handles.append(h)

    system_names = ['Lock Limit', 'Resume Limit', 'Sunlight']
    sys_group = []
    model_group = []
    baseline_group = []
    
    # Categorize handles for grouped legend display
    for h, l in zip(unique_handles, unique_labels):
        if l in system_names:
            sys_group.append((h, l))
        elif l.startswith('Batt ('):
            baseline_group.append((h, l))
        else:
            model_group.append((h, l))
            
    sys_group.sort(key=lambda x: system_names.index(x[1])) 
    model_group.sort(key=lambda x: x[1])                   
    baseline_group.sort(key=lambda x: x[1])                
    

    sys_handles = [x[0] for x in sys_group]
    sys_labels = [x[1] for x in sys_group]
    
    sys_legend = ax.legend(sys_handles, sys_labels, loc='upper left', 
                           frameon=True, framealpha=0.9, edgecolor='none', fontsize=8)
    ax.add_artist(sys_legend) # Prevents the second legend from overwriting this one
    
    bottom_items = model_group + baseline_group
    bottom_handles = [x[0] for x in bottom_items]
    bottom_labels = [x[1] for x in bottom_items]
    
    ax.legend(bottom_handles, bottom_labels, loc='upper center', bbox_to_anchor=(0.5, -0.22), 
            ncol=2, frameon=False, fontsize=8) # Changed ncol=3 to 2 to narrow the footprint
            
    plt.subplots_adjust(bottom=0.45) 

    save_path = Path(output_dir) / f"{case_name}_STATIC.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()

def plot_energy_margin(logs, naive_states, case_name, output_dir, 
                        plot_accuracy_baseline=False, 
                        plot_efficiency_baseline=False, 
                        plot_throughput_baseline=False,
                        plot_true_naive_baseline=False,
                        plot_cheapest_baseline=False,
                        plot_fastest_baseline=False):
    """
    Plots the Energy Margin (Surplus vs Deficit) against 
    the dynamic requirements of the orbit, color-coded by active model.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    # Enforce global serif font layout for native LaTeX integration
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })

    set_plot_style()
    t_plot = np.array(logs['time_rel'])
    demand = np.array(logs['demand_infs'])
    budget = np.array(logs['step_budget_j'])

    # Standard single-column sizing
    fig, ax = plt.subplots(figsize=(3.5, 3.0))

    baseline_colors = {
        'True_Naive': 'tab:gray',
        'High_Accuracy': 'tab:blue',
        'High_Throughput': 'tab:green',
        'High_Efficiency': 'tab:olive',
        'Cheapest': 'tab:purple',
        'Fastest': 'tab:red'
    }

    handles_base = []
    labels_base = []

    # --- Static Baselines (Togglable) ---
    # Margin = Budget - Required Energy (Demand * Model Energy Cost)
    if plot_true_naive_baseline and 'True_Naive' in naive_states:
        margin = budget - (demand * naive_states['True_Naive']['model']['eng_j'])
        line, = ax.plot(t_plot, margin, color=baseline_colors['True_Naive'],
                alpha=0.8, linewidth=1.0, label='True Naive')
        handles_base.append(line)
        labels_base.append('True Naive')

    if plot_accuracy_baseline and 'High_Accuracy' in naive_states:
        margin = budget - (demand * naive_states['High_Accuracy']['model']['eng_j'])
        line, = ax.plot(t_plot, margin, color=baseline_colors['High_Accuracy'],
                alpha=0.8, linewidth=1.0, label='High Accuracy')
        handles_base.append(line)
        labels_base.append('High Accuracy')
        
    if plot_throughput_baseline and 'High_Throughput' in naive_states:
        margin = budget - (demand * naive_states['High_Throughput']['model']['eng_j'])
        line, = ax.plot(t_plot, margin, color=baseline_colors['High_Throughput'],
                alpha=0.8, linewidth=1.0, label='High Throughput')
        handles_base.append(line)
        labels_base.append('High Throughput')
        
    if plot_efficiency_baseline and 'High_Efficiency' in naive_states:
        margin = budget - (demand * naive_states['High_Efficiency']['model']['eng_j'])
        line, = ax.plot(t_plot, margin, color=baseline_colors['High_Efficiency'],
                alpha=0.8, linewidth=1.0, label='High Efficiency')
        handles_base.append(line)
        labels_base.append('High Efficiency')
    
    if plot_cheapest_baseline and 'Cheapest' in naive_states:
        margin = budget - (demand * naive_states['Cheapest']['model']['eng_j'])
        line, = ax.plot(t_plot, margin, color=baseline_colors['Cheapest'],
                alpha=0.8, linewidth=1.0, label='Maximum inf/J')
        handles_base.append(line)
        labels_base.append('Maximum inf/J')
    
    if plot_fastest_baseline and 'Fastest' in naive_states:
        margin = budget - (demand * naive_states['Fastest']['model']['eng_j'])
        line, = ax.plot(t_plot, margin, color=baseline_colors['Fastest'],
                alpha=0.8, linewidth=1.0, label='Maximum inf/s')
        handles_base.append(line)
        labels_base.append('Maximum inf/s')

    # --- Dynamic System (RADMA) --- 
    active_eng_j = np.array(logs['active_eng_j'])
    dynamic_margin = budget - (demand * active_eng_j)
    
    # Generate the color mapping and plot the segmented dynamic line
    color_dict = _get_model_colors(logs['model_name'])
    handles_dyn, labels_dyn = _plot_segmented_line(
        ax, t_plot, dynamic_margin, logs['model_name'], color_dict, ylabel='Energy Margin (J)'
    )

    # Zero Line (Requirement exactly met)
    line_zero = ax.axhline(0, color='black', linestyle=':', linewidth=1.0, alpha=0.5, label='Budget Met (0 Margin)')

    # Highlighting
    fill_surplus = ax.fill_between(t_plot, 0, dynamic_margin, where=(dynamic_margin > 0),
                    color='tab:green', alpha=0.15, label='Surplus Energy')
    fill_deficit = ax.fill_between(t_plot, 0, dynamic_margin, where=(dynamic_margin < 0),
                    color='tab:red', alpha=0.15, label='Energy Deficit')

    # Formatting overrides
    ax.set_ylabel('Energy Margin (J/step)', fontsize=10)
    ax.set_xlabel('Mission Time (s)', fontsize=10)
    ax.tick_params(axis='both', labelsize=8)

    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    all_raw_handles = handles_dyn + handles_base + [line_zero, fill_surplus, fill_deficit]
    all_raw_labels = labels_dyn + labels_base + ['Budget Met (0 Margin)', 'Surplus Energy', 'Energy Deficit']
    
    unique_labels = []
    unique_handles = []
    
    # Deduplicate legend items
    for h, l in zip(all_raw_handles, all_raw_labels):
        if l not in unique_labels:
            unique_labels.append(l)
            unique_handles.append(h)

    ax.legend(unique_handles, unique_labels, loc='upper center',
            bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, fontsize=8)
    
    ax.set_xlim(0,30000)
    ax.set_ylim(-0.6
                ,0.6)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.35) # Make room for the legend underneath

    save_path = Path(output_dir) / f"{case_name}_energy_margin.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()

def plot_inference_margin(logs, naive_states, case_name, output_dir, 
                        plot_accuracy_baseline=False, 
                        plot_efficiency_baseline=False, 
                        plot_throughput_baseline=False,
                        plot_true_naive_baseline=False,
                        plot_cheapest_baseline=False,
                        plot_fastest_baseline=False):
    """
    Plots the Inference Throughput Margin (Surplus vs Deficit) against 
    the dynamic requirements of the orbit, color-coded by active model.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    # Enforce global serif font layout for native LaTeX integration
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })

    set_plot_style()
    t_plot = np.array(logs['time_rel'])
    demand = np.array(logs['demand_infs'])

    # Standard single-column sizing
    fig, ax = plt.subplots(figsize=(3.5, 3.0))

    baseline_colors = {
        'True_Naive': 'tab:gray',
        'High_Accuracy': 'tab:blue',
        'High_Throughput': 'tab:green',
        'High_Efficiency': 'tab:olive',
        'Cheapest': 'tab:purple',
        'Fastest': 'tab:red'
    }

    handles_base = []
    labels_base = []

    # --- Static Baselines (Togglable) ---
    if plot_true_naive_baseline and 'True_Naive' in naive_states:
        margin = naive_states['True_Naive']['ips'] - demand
        line, = ax.plot(t_plot, margin, color=baseline_colors['True_Naive'],
                alpha=0.8, linewidth=1.0, label='True Naive')
        handles_base.append(line)
        labels_base.append('True Naive')

    if plot_accuracy_baseline and 'High_Accuracy' in naive_states:
        margin = naive_states['High_Accuracy']['ips'] - demand
        line, = ax.plot(t_plot, margin, color=baseline_colors['High_Accuracy'],
                alpha=0.8, linewidth=1.0, label='High Accuracy')
        handles_base.append(line)
        labels_base.append('High Accuracy')
        
    if plot_throughput_baseline and 'High_Throughput' in naive_states:
        margin = naive_states['High_Throughput']['ips'] - demand
        line, = ax.plot(t_plot, margin, color=baseline_colors['High_Throughput'],
                alpha=0.8, linewidth=1.0, label='High Throughput')
        handles_base.append(line)
        labels_base.append('High Throughput')
        
    if plot_efficiency_baseline and 'High_Efficiency' in naive_states:
        margin = naive_states['High_Efficiency']['ips'] - demand
        line, = ax.plot(t_plot, margin, color=baseline_colors['High_Efficiency'],
                alpha=0.8, linewidth=1.0, label='High Efficiency')
        handles_base.append(line)
        labels_base.append('High Efficiency')
    
    if plot_cheapest_baseline and 'Cheapest' in naive_states:
        margin = naive_states['Cheapest']['ips'] - demand
        line, = ax.plot(t_plot, margin, color=baseline_colors['Cheapest'],
                alpha=0.8, linewidth=1.0, label='Maximum inf/J')
        handles_base.append(line)
        labels_base.append('Maximum inf/J')
    
    if plot_fastest_baseline and 'Fastest' in naive_states:
        margin = naive_states['Fastest']['ips'] - demand
        line, = ax.plot(t_plot, margin, color=baseline_colors['Fastest'],
                alpha=0.8, linewidth=1.0, label='Maximum inf/s')
        handles_base.append(line)
        labels_base.append('FMaximum inf/s')

    # --- Dynamic System (RADMA) --- 
    active_ips = np.array(logs['active_ips'])
    dynamic_margin = active_ips - demand
    
    # Generate the color mapping and plot the segmented dynamic line
    color_dict = _get_model_colors(logs['model_name'])
    handles_dyn, labels_dyn = _plot_segmented_line(
        ax, t_plot, dynamic_margin, logs['model_name'], color_dict, ylabel='Inference Margin (Inf/s)'
    )

    # Zero Line (Requirement exactly met)
    line_zero = ax.axhline(0, color='black', linestyle=':', linewidth=1.0, alpha=0.5, label='Demand Met (0 Margin)')

    # Highlighting
    fill_surplus = ax.fill_between(t_plot, 0, dynamic_margin, where=(dynamic_margin > 0),
                    color='tab:green', alpha=0.15, label='Surplus Capacity')
    fill_deficit = ax.fill_between(t_plot, 0, dynamic_margin, where=(dynamic_margin < 0),
                    color='tab:red', alpha=0.15, label='Processing Deficit')

    # Formatting overrides
    ax.set_ylabel('Throughput Margin (inf/s)', fontsize=10)
    ax.set_xlabel('Mission Time (s)', fontsize=10)
    ax.tick_params(axis='both', labelsize=8)

    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    all_raw_handles = handles_dyn + handles_base + [line_zero, fill_surplus, fill_deficit]
    all_raw_labels = labels_dyn + labels_base + ['Demand Met (0 Margin)', 'Surplus Capacity', 'Processing Deficit']
    
    unique_labels = []
    unique_handles = []
    
    # Deduplicate legend items
    for h, l in zip(all_raw_handles, all_raw_labels):
        if l not in unique_labels:
            unique_labels.append(l)
            unique_handles.append(h)

    ax.legend(unique_handles, unique_labels, loc='upper center',
            bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, fontsize=8)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.35) # Make room for the legend underneath

    save_path = Path(output_dir) / f"{case_name}_throughput_margin.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()

def plot_mission(logs, naive_states, case_name, cfg, output_dir, 
                plot_accuracy_baseline=False, 
                plot_efficiency_baseline=False, 
                plot_throughput_baseline=False,
                plot_true_naive_baseline=False):
    import numpy as np
    import matplotlib.pyplot as plt
    
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })
    
    set_plot_style()
    t_plot = np.array(logs['time_rel'])
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.5), sharex=True, gridspec_kw={'hspace': 0.15}) 

    baseline_colors = {
        'True_Naive': 'tab:gray',
        'High_Accuracy': 'tab:blue', 
        'High_Throughput': 'tab:green',
        'High_Efficiency': 'tab:olive',
        'Cheapest': 'tab:purple',
        'Fastest': 'tab:red'
    }
    
    color_dict = _get_model_colors(logs['model_name'])
    
    yield_scaled = np.array(logs['cum_correct']) / 100000.0
    handles_yield, labels_yield = _plot_segmented_line(ax1, t_plot, yield_scaled, logs['model_name'], color_dict, ylabel="Yield ($10^5$ infs)")
    
    if plot_true_naive_baseline and 'True_Naive' in naive_states:
        line, = ax1.plot(t_plot, np.array(naive_states['True_Naive']['logs_cum_correct']) / 100000.0, 
                        color=baseline_colors['True_Naive'], linestyle='--', alpha=0.8, linewidth=1.2, label='Yield (True Naive)')
        handles_yield.append(line)
        labels_yield.append('Yield (True Naive)')

    if plot_accuracy_baseline and 'High_Accuracy' in naive_states:
        line, = ax1.plot(t_plot, np.array(naive_states['High_Accuracy']['logs_cum_correct']) / 100000.0, 
                        color=baseline_colors['High_Accuracy'], linestyle='--', alpha=0.8, linewidth=1.2, label='Yield (High Acc)')
        handles_yield.append(line)
        labels_yield.append('Yield (High Acc)')
        
    if plot_throughput_baseline and 'High_Throughput' in naive_states:
        line, = ax1.plot(t_plot, np.array(naive_states['High_Throughput']['logs_cum_correct']) / 100000.0, 
                        color=baseline_colors['High_Throughput'], linestyle='--', alpha=0.8, linewidth=1.2, label='Yield (High Thr)')
        handles_yield.append(line)
        labels_yield.append('Yield (High Thr)')
        
    if plot_efficiency_baseline and 'High_Efficiency' in naive_states:
        line, = ax1.plot(t_plot, np.array(naive_states['High_Efficiency']['logs_cum_correct']) / 100000.0, 
                        color=baseline_colors['High_Efficiency'], linestyle='--', alpha=0.8, linewidth=1.2, label='Yield (High Eff)')
        handles_yield.append(line)
        labels_yield.append('Yield (High Eff)')

    # Styling updates
    ax1.set_ylabel("Yield ($10^5$ infs)", fontsize=12)
    ax1.tick_params(axis='y', labelsize=10)
    ax1.grid(False)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    handles_batt, labels_batt = _plot_segmented_line(ax2, t_plot, logs['battery_wh'], logs['model_name'], color_dict, ylabel="Battery (Wh)")
    
    if plot_true_naive_baseline and 'True_Naive' in naive_states:
        ax2.plot(t_plot, naive_states['True_Naive']['logs_battery_wh'], 
                color=baseline_colors['True_Naive'], linestyle='-.', alpha=0.5, linewidth=1.0)
                
    if plot_accuracy_baseline and 'High_Accuracy' in naive_states:
        ax2.plot(t_plot, naive_states['High_Accuracy']['logs_battery_wh'], 
                color=baseline_colors['High_Accuracy'], linestyle='-.', alpha=0.5, linewidth=1.0)
        
    if plot_throughput_baseline and 'High_Throughput' in naive_states:
        ax2.plot(t_plot, naive_states['High_Throughput']['logs_battery_wh'], 
                color=baseline_colors['High_Throughput'], linestyle='-.', alpha=0.5, linewidth=1.0)
        
    if plot_efficiency_baseline and 'High_Efficiency' in naive_states:
        ax2.plot(t_plot, naive_states['High_Efficiency']['logs_battery_wh'], 
                color=baseline_colors['High_Efficiency'], linestyle='-.', alpha=0.5, linewidth=1.0)

    line_lock = ax2.axhline(cfg['battery_capacity_wh']*cfg['compute_disable_pct'], color='tab:red', linestyle=':', linewidth=1.0, label='Lock Limit')
    line_resume = ax2.axhline(cfg['battery_capacity_wh']*cfg['compute_enable_pct'], color='tab:green', linestyle=':', linewidth=1.0, label='Resume Limit')
    
    lit = np.array(logs['is_lit'])
    fill_sun = ax2.fill_between(t_plot, 0, 1, where=(lit > 0.5), transform=ax2.get_xaxis_transform(), 
                    color='gold', alpha=0.15, label='Sunlight')
    
    # Styling updates
    ax2.set_xlabel('Mission Time (s)', fontsize=12)
    ax2.set_ylabel('Battery (Wh)', fontsize=12)
    ax2.tick_params(axis='both', labelsize=10)
    ax2.grid(False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    

    unique_labels = []
    unique_handles = []
    
    all_raw_handles = handles_yield + [line_lock, line_resume, fill_sun]
    all_raw_labels = labels_yield + ['Lock Limit', 'Resume Limit', 'Sunlight']
    
    for h, l in zip(all_raw_handles, all_raw_labels):
        if l not in unique_labels:
            unique_labels.append(l)
            unique_handles.append(h)

    system_names = ['Lock Limit', 'Resume Limit', 'Sunlight']
    sys_group = []
    model_group = []
    baseline_group = []
    
    for h, l in zip(unique_handles, unique_labels):
        if l in system_names:
            sys_group.append((h, l))
        elif l.startswith('Yield'):
            baseline_group.append((h, l))
        else:
            model_group.append((h, l))
            
    sys_group.sort(key=lambda x: system_names.index(x[1])) 
    model_group.sort(key=lambda x: x[1])                   
    baseline_group.sort(key=lambda x: x[1])                
    
    sorted_legend = sys_group + model_group + baseline_group
    
    final_handles = [x[0] for x in sorted_legend]
    final_labels = [x[1] for x in sorted_legend]

    # Bumped legend fontsize from 6 to 9
    ax2.legend(final_handles, final_labels, loc='upper center', bbox_to_anchor=(0.5, -0.25), 
            ncol=3, frameon=False, fontsize=9)
            
    plt.tight_layout()
    plt.subplots_adjust(top=0.90) 
    
    # Save as PDF
    save_path = output_dir / f"{case_name}_STATIC.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()

def plot_delivered_yield(logs, naive_states, case_name, output_dir, 
                        plot_accuracy_baseline=False, 
                        plot_efficiency_baseline=False, 
                        plot_throughput_baseline=False,
                        plot_true_naive_baseline=False,
                        plot_cheapest_baseline=False,
                        plot_fastest_baseline=False):
    """
    Plots the instantaneous correct inferences delivered versus the ideal demand.
    Shows the actual accuracy-adjusted productivity of the system over time.
    """

    # Enforce global serif font layout for native LaTeX integration
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })

    set_plot_style()
    t_plot = np.array(logs['time_rel'])
    demand = np.array(logs['demand_infs'])

    # Standard single-column sizing
    fig, ax = plt.subplots(figsize=(3.5, 3.5))

    baseline_colors = {
        'True_Naive': 'tab:gray',
        'High_Accuracy': 'tab:blue',
        'High_Throughput': 'tab:green',
        'High_Efficiency': 'tab:olive',
        'Cheapest': 'tab:purple',
        'Fastest': 'tab:red'
    }

    handles_base = []
    labels_base = []

    # 1. Plot Ideal Demand (The Envelope)
    # This represents 100% accuracy on all demanded inferences
    fill_ideal = ax.fill_between(t_plot, 0, demand, color='tab:gray', alpha=0.10, label='Ideal Yield (Demand)')
    line_ideal, = ax.plot(t_plot, demand, color='black', linestyle=':', linewidth=1.0, alpha=0.5, label='Demand Envelope')

    # Helper function to extract step-by-step correct inferences from cumulative logs
    def get_baseline_step_yield(ns):
        cum = np.array(ns['logs_cum_correct'])
        # Prepend the first value so the array length matches t_plot after differencing
        return np.concatenate(([cum[0]], np.diff(cum)))

    # --- Static Baselines (Togglable) ---
    if plot_true_naive_baseline and 'True_Naive' in naive_states:
        step_yield = get_baseline_step_yield(naive_states['True_Naive'])
        line, = ax.plot(t_plot, step_yield, color=baseline_colors['True_Naive'],
                alpha=0.8, linewidth=1.0, label='True Naive')
        handles_base.append(line)
        labels_base.append('True Naive')

    if plot_accuracy_baseline and 'High_Accuracy' in naive_states:
        step_yield = get_baseline_step_yield(naive_states['High_Accuracy'])
        line, = ax.plot(t_plot, step_yield, color=baseline_colors['High_Accuracy'],
                alpha=0.8, linewidth=1.0, label='High Accuracy')
        handles_base.append(line)
        labels_base.append('High Accuracy')
        
    if plot_throughput_baseline and 'High_Throughput' in naive_states:
        step_yield = get_baseline_step_yield(naive_states['High_Throughput'])
        line, = ax.plot(t_plot, step_yield, color=baseline_colors['High_Throughput'],
                alpha=0.8, linewidth=1.0, label='High Throughput')
        handles_base.append(line)
        labels_base.append('High Throughput')
        
    if plot_efficiency_baseline and 'High_Efficiency' in naive_states:
        step_yield = get_baseline_step_yield(naive_states['High_Efficiency'])
        line, = ax.plot(t_plot, step_yield, color=baseline_colors['High_Efficiency'],
                alpha=0.8, linewidth=1.0, label='High Efficiency')
        handles_base.append(line)
        labels_base.append('High Efficiency')
    
    if plot_cheapest_baseline and 'Cheapest' in naive_states:
        step_yield = get_baseline_step_yield(naive_states['Cheapest'])
        line, = ax.plot(t_plot, step_yield, color=baseline_colors['Cheapest'],
                alpha=0.8, linewidth=1.0, label='Maximum inf/J')
        handles_base.append(line)
        labels_base.append('Maximum inf/J')
    
    if plot_fastest_baseline and 'Fastest' in naive_states:
        step_yield = get_baseline_step_yield(naive_states['Fastest'])
        line, = ax.plot(t_plot, step_yield, color=baseline_colors['Fastest'],
                linestyle='--', alpha=0.8, linewidth=1.0, label='Maximum inf/s')
        handles_base.append(line)
        labels_base.append('Maximum inf/s')

    # --- Dynamic System (RADMA) --- 
    # Handle NaNs in accuracy where processed infs were 0
    throughput = np.array(logs['throughput_infs'])
    accuracy = np.nan_to_num(np.array(logs['avg_accuracy']), nan=0.0)
    dynamic_yield = throughput * accuracy
    
    # Generate the color mapping and plot the segmented dynamic line
    color_dict = _get_model_colors(logs['model_name'])
    handles_dyn, labels_dyn = _plot_segmented_line(
        ax, t_plot, dynamic_yield, logs['model_name'], color_dict, ylabel='Correct Inferences / Step'
    )

    # Formatting overrides
    ax.set_xlabel('Mission Time (s)', fontsize=10)
    ax.tick_params(axis='both', labelsize=8)

    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # --- Dual Legend Construction ---
    all_raw_handles = handles_dyn + handles_base + [line_ideal, fill_ideal]
    all_raw_labels = labels_dyn + labels_base + ['Demand Envelope', 'Ideal Yield']
    
    unique_labels = []
    unique_handles = []
    
    # Deduplicate legend items
    for h, l in zip(all_raw_handles, all_raw_labels):
        if l not in unique_labels:
            unique_labels.append(l)
            unique_handles.append(h)

    system_names = ['Demand Envelope', 'Ideal Yield']
    sys_group, model_group, baseline_group = [], [], []
    
    for h, l in zip(unique_handles, unique_labels):
        if l in system_names:
            sys_group.append((h, l))
        elif l in labels_base:
            baseline_group.append((h, l))
        else:
            model_group.append((h, l))
            
    sys_group.sort(key=lambda x: system_names.index(x[1])) 
    
    # 1. System Legend (Inside Upper Right, to stay out of the way of the low valleys)
    sys_handles = [x[0] for x in sys_group]
    sys_labels = [x[1] for x in sys_group]
    
    sys_legend = ax.legend(sys_handles, sys_labels, loc='upper right', 
                        frameon=True, framealpha=0.9, edgecolor='none', fontsize=8)
    ax.add_artist(sys_legend)
    
    # 2. Models & Baselines Legend (Outside Bottom)
    bottom_items = model_group + baseline_group
    bottom_handles = [x[0] for x in bottom_items]
    bottom_labels = [x[1] for x in bottom_items]
    
    ax.legend(bottom_handles, bottom_labels, loc='upper center', bbox_to_anchor=(0.5, -0.22), 
            ncol=2, frameon=False, fontsize=8)
    
    ax.set_xlim(4300,10200)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.40) # Make room for the legend underneath

    save_path = Path(output_dir) / f"{case_name}_delivered_yield.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()

def plot_cumulative_yield(logs, naive_states, case_name, output_dir, 
                        plot_accuracy_baseline=False, 
                        plot_efficiency_baseline=False, 
                        plot_throughput_baseline=False,
                        plot_true_naive_baseline=False,
                        plot_cheapest_baseline=False,
                        plot_fastest_baseline=False):
    """
    Plots the total cumulative correct inferences delivered over the mission.
    Shows the macro-level performance advantage of dynamic RADMA vs static baselines.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    # Enforce global serif font layout for native LaTeX integration
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })

    set_plot_style()
    t_plot = np.array(logs['time_rel'])

    # Standard single-column sizing
    fig, ax = plt.subplots(figsize=(3.5, 3.5))

    baseline_colors = {
        'True_Naive': 'tab:gray',
        'High_Accuracy': 'tab:blue',
        'High_Throughput': 'tab:green',
        'High_Efficiency': 'tab:olive',
        'Cheapest': 'tab:purple',
        'Fastest': 'tab:red'
    }

    handles_base = []
    labels_base = []

    # --- Static Baselines (Togglable) ---
    if plot_true_naive_baseline and 'True_Naive' in naive_states:
        line, = ax.plot(t_plot, naive_states['True_Naive']['logs_cum_correct'], color=baseline_colors['True_Naive'],
                alpha=0.8, linewidth=1.5, linestyle='--', label='True Naive')
        handles_base.append(line)
        labels_base.append('True Naive')

    if plot_accuracy_baseline and 'High_Accuracy' in naive_states:
        line, = ax.plot(t_plot, naive_states['High_Accuracy']['logs_cum_correct'], color=baseline_colors['High_Accuracy'],
                alpha=0.8, linewidth=1.5, linestyle='--', label='High Accuracy')
        handles_base.append(line)
        labels_base.append('High Accuracy')
        
    if plot_throughput_baseline and 'High_Throughput' in naive_states:
        line, = ax.plot(t_plot, naive_states['High_Throughput']['logs_cum_correct'], color=baseline_colors['High_Throughput'],
                alpha=0.8, linewidth=1.5, linestyle='--', label='High Throughput')
        handles_base.append(line)
        labels_base.append('High Throughput')
        
    if plot_efficiency_baseline and 'High_Efficiency' in naive_states:
        line, = ax.plot(t_plot, naive_states['High_Efficiency']['logs_cum_correct'], color=baseline_colors['High_Efficiency'],
                alpha=0.8, linewidth=1.5, linestyle='--', label='High Efficiency')
        handles_base.append(line)
        labels_base.append('High Efficiency')
    
    if plot_cheapest_baseline and 'Cheapest' in naive_states:
        line, = ax.plot(t_plot, naive_states['Cheapest']['logs_cum_correct'], color=baseline_colors['Cheapest'],
                alpha=0.8, linewidth=1.5, linestyle='--', label='Maximum inf/J')
        handles_base.append(line)
        labels_base.append('Maximum inf/J')
    
    if plot_fastest_baseline and 'Fastest' in naive_states:
        line, = ax.plot(t_plot, naive_states['Fastest']['logs_cum_correct'], color=baseline_colors['Fastest'],
                alpha=0.8, linewidth=1.5, linestyle='--', label='Maximum inf/s')
        handles_base.append(line)
        labels_base.append('Maximum inf/s')

    # --- Dynamic System (RADMA) --- 
    cumulative_yield = np.array(logs['cum_correct'])
    
    # Generate the color mapping and plot the segmented dynamic line
    color_dict = _get_model_colors(logs['model_name'])
    handles_dyn, labels_dyn = _plot_segmented_line(
        ax, t_plot, cumulative_yield, logs['model_name'], color_dict, ylabel='Cumulative Correct Inferences'
    )

    # Formatting overrides
    ax.set_xlabel('Mission Time (s)', fontsize=10)
    ax.set_ylabel('Cumulative Correct Inferences', fontsize=10)
    ax.tick_params(axis='both', labelsize=8)

    # Force scientific notation on the y-axis so large yield numbers don't bleed off the page
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
    ax.yaxis.get_offset_text().set_fontsize(8)

    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # --- Legend Construction ---
    all_raw_handles = handles_dyn + handles_base
    all_raw_labels = labels_dyn + labels_base
    
    unique_labels = []
    unique_handles = []
    
    for h, l in zip(all_raw_handles, all_raw_labels):
        if l not in unique_labels:
            unique_labels.append(l)
            unique_handles.append(h)

    ax.legend(unique_handles, unique_labels, loc='upper center', bbox_to_anchor=(0.5, -0.22), 
            ncol=2, frameon=False, fontsize=8)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.35) 

    save_path = Path(output_dir) / f"{case_name}_cumulative_yield.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()

def plot_orbit_dynamics(logs, case_name, output_dir):
    set_plot_style()
    clean_name = case_name.replace('_', ' ')
    t_plot = np.array(logs['time_rel'])
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(f"case study: {clean_name}\norbit & data dynamics", y=0.98)

    ax1.plot(t_plot, logs['alt_km'], color='gray', label='Altitude')
    ax1.set_ylabel('Altitude (km)')
    
    ax1_t = ax1.twinx()
    ax1_t.plot(t_plot, logs['speed_km_s'], 'r--', label='ground speed')
    ax1_t.set_ylabel('speed (km/s)', color='r')
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax1_t.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')
    ax1.grid(True, alpha=0.3)

    demand = np.array(logs['demand_infs'])
    dwell = np.array(logs['dwell_time_s'])
    
    ax2.plot(t_plot, dwell, color='tab:blue', label='frame dwell time (s)')
    ax2.set_ylabel('available time per frame (s)', color='tab:blue')
    ax2.set_xlabel('mission time (s)')
    
    ax2_t = ax2.twinx()
    ax2_t.fill_between(t_plot, demand, color='tab:orange', alpha=0.3, label='inference demand')
    ax2_t.plot(t_plot, demand, color='tab:orange', linewidth=2)
    ax2_t.set_ylabel('workload demand (infs/sec)', color='tab:orange')
    
    lines_3, labels_3 = ax2.get_legend_handles_labels()
    lines_4, labels_4 = ax2_t.get_legend_handles_labels()
    ax2.legend(lines_3 + lines_4, labels_3 + labels_4, loc='upper left')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path = output_dir / f"{case_name}_orbit_dynamics.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_naive_blitz(logs, naive_states, case_name, cfg, output_dir):
    set_plot_style()
    clean_name = case_name.replace('_', ' ')
    t_plot = np.array(logs['time_rel'])
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12), sharex=True, gridspec_kw={'hspace': 0.2})
    fig.suptitle(f"case study: {clean_name}\nnaive blitz comparison", y=0.96)

    colors = {'High_Accuracy': 'tab:blue', 'High_Throughput': 'tab:red', 'High_Efficiency': 'tab:purple'}
    
    ax1.plot(t_plot, logs['battery_wh'], color='black', linewidth=3.5, label='dynamic (predictive)')
    for name, ns in naive_states.items():
        clean_naive = name.replace('_', ' ')
        ax1.plot(t_plot, ns['logs_battery_wh'], color=colors[name], linestyle='--', alpha=0.8, label=f'naive ({clean_naive})')

    ax1.axhline(cfg['battery_capacity_wh']*cfg['compute_disable_pct'], color='red', linestyle=':', alpha=0.5, label='shutoff limit')
    
    lit = np.array(logs['is_lit'])
    ax1.fill_between(t_plot, 0, 1, where=(lit > 0.5), transform=ax1.get_xaxis_transform(), color='gold', alpha=0.2, label='sunlight')
    
    ax1.set_ylabel('battery (wh)')
    ax1.set_title('battery management strategies')
    ax1.legend(loc='lower right', framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    ax2.plot(t_plot, logs['cum_correct'], color='black', linewidth=3.5, label='dynamic system')
    for name, ns in naive_states.items():
        clean_naive = name.replace('_', ' ')
        ax2.plot(t_plot, ns['logs_cum_correct'], color=colors[name], linestyle='--', alpha=0.8, label=f'naive ({clean_naive})')

    ax2.set_xlabel('mission time (s)')
    ax2.set_ylabel('cumulative correct inferences')
    ax2.set_title('inference yield')
    ax2.legend(loc='upper left', framealpha=0.9)
    ax2.grid(True, alpha=0.3)

    save_path = output_dir / f"{case_name}_naive_blitz.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_horizon_sweep(results, best_horizon, frames_per_orbit, case_name, output_dir):
    set_plot_style()
    clean_name = case_name.replace('_', ' ')
    
    horizons = [r[0] for r in results]
    infs = [r[1] for r in results]
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    ax.plot(horizons, infs, marker='o', color='tab:blue', linewidth=2.5, label='total correct inferences')
    
    best_inf = next(r[1] for r in results if r[0] == best_horizon)
    ax.plot(best_horizon, best_inf, marker='*', color='gold', markersize=18, label=f'optimal horizon ({best_horizon})')
    ax.axvline(x=frames_per_orbit, color='tab:red', linestyle='--', alpha=0.7, label=f'frames per orbit (~{frames_per_orbit})')
    
    ax.set_title(f"decision horizon optimization\n{clean_name}")
    ax.set_xlabel("budget horizon (frames)")
    ax.set_ylabel("total inferences yield")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = output_dir / f"{case_name}_optimization_curve.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

def plot_single(logs, case_name, output_dir):
    """
    Plots exactly one orbit of altitude and ground speed, 
    sliced to start and end exactly between apogee and perigee.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    
    # Force paper-quality serif fonts globally
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })
    
    set_plot_style()

    # --- Hokie colors ---
    COLOR_ORBIT = '#861F41'  # Hokie Stone maroon
    COLOR_SPEED = '#E5751F'  # Hokie orange
    
    t = np.array(logs['time_rel'])
    alt = np.array(logs['alt_km'])
    speed = np.array(logs['speed_km_s'])
    
    # 1. Find the mean altitude to identify the midpoints between apo/peri
    mean_alt = np.mean(alt)
    
    # 2. Find zero-crossings of (alt - mean_alt)
    alt_centered = alt - mean_alt
    crossings = np.where(np.diff(np.sign(alt_centered)))[0]
    
    # We need at least 3 crossings to capture a full orbit from the exact same phase
    if len(crossings) >= 3:
        start_idx = crossings[0]
        end_idx = crossings[2] 
    else:
        start_idx = 0
        end_idx = len(t) - 1
        print(f"[warn] Could not isolate a full orbit for {case_name}. Plotting available data.")
        
    t_slice = t[start_idx:end_idx]
    t_slice_norm = t_slice - t_slice[0]
    alt_slice = alt[start_idx:end_idx]
    speed_slice = speed[start_idx:end_idx]
    
    fig, ax1 = plt.subplots(figsize=(3.5, 2.4))
    
    # Plot Altitude on the left axis
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Orbital Altitude (km)', color=COLOR_ORBIT, fontsize=12)
    line1, = ax1.plot(t_slice_norm, alt_slice, color=COLOR_ORBIT, linewidth=1.5, label='Altitude')
    ax1.tick_params(axis='both', labelsize=10)
    ax1.tick_params(axis='y', labelcolor=COLOR_ORBIT)
    ax1.grid(False) # Removed grid for pure white background
    ax1.spines['top'].set_visible(False)
    
    # Plot Speed on the right axis
    ax2 = ax1.twinx()  
    ax2.set_ylabel('Ground Track Speed (km/s)', color=COLOR_SPEED, fontsize=12)  
    line2, = ax2.plot(t_slice_norm, speed_slice, color=COLOR_SPEED, linewidth=1.5, linestyle='--', label='Ground Speed')
    ax2.tick_params(axis='y', labelsize=10, labelcolor=COLOR_SPEED)
    ax2.spines['top'].set_visible(False)
    
    alt_span = np.max(alt_slice) - np.min(alt_slice)
    ax1.set_ylim(np.min(alt_slice) - (0.1 * alt_span), np.max(alt_slice) + (0.1 * alt_span))
    
    spd_span = np.max(speed_slice) - np.min(speed_slice)
    ax2.set_ylim(np.min(speed_slice) - (0.1 * spd_span), np.max(speed_slice) + (0.1 * spd_span))
    
    lines = [line1, line2]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper center', bbox_to_anchor=(0.5, 1.25), ncol=2, frameon=False, fontsize=10)
    
    plt.tight_layout()
    # Save as PDF
    save_path = output_dir / f"{case_name}_orbit_motivation.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()

def plot_static_failure_motivation(logs, naive_states, case_name, cfg, output_dir, failure_time_s=None):
    """
    Isolates and plots the failure mode of a static, high-accuracy model deployment 
    during power constraints. Uses Hokie colors. Formatted for paper layout.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    
    # Enforce global serif font layout for native LaTeX integration
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })
    
    set_plot_style()
    
    if 'High_Accuracy' not in naive_states:
        print(f"[warn] High_Accuracy baseline missing for {case_name}. Cannot plot failure.")
        return
        
    t_plot = np.array(logs['time_rel'])
    battery = np.array(naive_states['High_Accuracy']['logs_battery_wh'])
    yield_arr = np.array(naive_states['High_Accuracy']['logs_cum_correct'])
    lit = np.array(logs['is_lit'])
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.0), sharex=True, gridspec_kw={'hspace': 0.15})
    
    # --- Hokie colors ---
    COLOR_BATT = '#861F41'   # Hokie maroon
    COLOR_YIELD = '#E5751F'  # Hokie orange
    COLOR_LINES = '#75787b'  # neutral gray
    
    # --- Top Pane: Cumulative Yield ---
    ax1.plot(t_plot, yield_arr, color=COLOR_YIELD, linewidth=1.5, label='Cumulative Yield')
    
    # Styling updates for top pane
    ax1.set_ylabel('Total Inferences', fontsize=12)
    ax1.tick_params(axis='both', labelsize=10)
    
    # Force scientific notation on the y-axis
    ax1.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
    # Ensure the '1e5' multiplier matches the tick font size
    ax1.yaxis.get_offset_text().set_fontsize(10)
    
    ax1.grid(False) # Removed grid
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    # Legend directly on the subplot
    ax1.legend(loc='upper left', frameon=True, fontsize=10) 
    
    # --- Bottom Pane: Battery & Thresholds ---
    ax2.plot(t_plot, battery, color=COLOR_BATT, linewidth=1.5, label='Battery (Static)')
    
    lock_limit = cfg['battery_capacity_wh'] * cfg['compute_disable_pct']
    resume_limit = cfg['battery_capacity_wh'] * cfg['compute_enable_pct']
    
    ax2.axhline(lock_limit, color='#51c29b', linestyle=':', linewidth=1.0, label='Lockout Threshold')
    ax2.axhline(resume_limit, color='#cd1d5b', linestyle='--', linewidth=1.0, label='Resume Threshold')
    
    # mark a power-degradation event only when one was actually injected (previously drawn at a
    # hard-coded t = 10000 s whenever the battery crossed the lockout threshold)
    if failure_time_s is not None:
        # Plotted on both panes for visual continuity, but NO labels so they don't enter the legends
        ax1.axvline(x=failure_time_s, color=COLOR_LINES, linestyle='-.', linewidth=1.0)
        ax2.axvline(x=failure_time_s, color=COLOR_LINES, linestyle='-.', linewidth=1.0)
    
    ax2.fill_between(t_plot, 0, 1, where=(lit > 0.5), transform=ax2.get_xaxis_transform(), 
                    color='gold', alpha=0.15, label='Sunlight')
    
    # Styling updates for bottom pane
    ax2.set_ylabel('Battery (Wh)', fontsize=12)
    ax2.set_xlabel('Mission Time (s)', fontsize=12)
    ax2.tick_params(axis='both', labelsize=10)
    ax2.grid(False) # Removed grid
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    
    # Battery Legend underneath the bottom pane (2 columns fits 4 items perfectly)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25), 
            ncol=2, frameon=False, fontsize=10)
    
    # Use tight_layout and add extra room at the bottom so the external legend isn't clipped
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25) 
    
    # Save as PDF for vector graphics
    save_path = output_dir / f"{case_name}_static_failure_motivation.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()

def plot_switching_comparison(series, sweep, ref_total, case_name, output_dir, bar_colors=None):
    """
    Effect of model-switching cost on RADMA. Top: cumulative correct inferences vs mission time for
    each variant in `series` ([{'label', 't', 'cum', 'color', 'linestyle'}]). Bottom: final yield of
    each switching policy, as a percentage of the cost-free run (`ref_total`), across the switching
    cost multipliers in `sweep` ({policy_label: {multiplier: (final_total, n_loads)}}); bars are annotated
    with the number of model loads. `bar_colors` optionally maps policy_label -> color.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    # Enforce global serif font layout for native LaTeX integration
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })

    set_plot_style()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 5.0), gridspec_kw={'hspace': 0.45, 'height_ratios': [3, 2]})

    # --- Top Pane: cumulative yield ---
    for s in series:
        ax1.plot(np.asarray(s['t']), np.asarray(s['cum']), color=s['color'], linestyle=s.get('linestyle', '-'),
                 linewidth=1.5, alpha=s.get('alpha', 1.0), label=s['label'])

    ax1.set_xlabel('Mission Time (s)', fontsize=10)
    ax1.set_ylabel('Cumulative Correct Inferences', fontsize=10)
    ax1.tick_params(axis='both', labelsize=8)
    ax1.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
    ax1.yaxis.get_offset_text().set_fontsize(8)
    ax1.grid(False)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(loc='upper left', frameon=False, fontsize=7)

    # --- Bottom Pane: switching-cost multiplier sweep ---
    policies = list(sweep.keys())
    mults = sorted({m for p in policies for m in sweep[p].keys()})
    x = np.arange(len(mults))
    width = 0.8 / max(1, len(policies))
    default_colors = ['#861F41', '#E5751F', '#75787b', '#51c29b']
    bar_colors = bar_colors or {}

    for k, p in enumerate(policies):
        vals = [sweep[p].get(m, (np.nan, 0))[0] / ref_total * 100.0 for m in mults]
        loads = [sweep[p].get(m, (np.nan, 0))[1] for m in mults]
        bars = ax2.bar(x + (k - (len(policies) - 1) / 2) * width, vals, width, color=bar_colors.get(p, default_colors[k % len(default_colors)]),
                       label=p)
        for b, n in zip(bars, loads):
            ax2.annotate(f"{n}", (b.get_x() + b.get_width() / 2, b.get_height()), ha='center', va='bottom',
                         fontsize=6, xytext=(0, 1), textcoords='offset points')

    ax2.axhline(100.0, color='black', linestyle=':', linewidth=1.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{m:g}x" for m in mults])
    ax2.set_xlabel('Switching Cost Multiplier', fontsize=10)
    ax2.set_ylabel('Yield vs. No-Cost (%)', fontsize=10)
    ax2.tick_params(axis='both', labelsize=8)
    finite = [sweep[p][m][0] / ref_total * 100.0 for p in policies for m in sweep[p]]
    if finite:
        lo = min(finite)
        ax2.set_ylim(max(0.0, lo - (100.0 - lo) * 0.5 - 1.0), 100.0 + max(1.0, (100.0 - lo) * 0.25))
    ax2.grid(False)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, fontsize=8,
               title='bar labels: model loads', title_fontsize=7)

    plt.tight_layout()

    save_path = Path(output_dir) / f"{case_name}_switching_comparison.pdf"
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()
    return save_path


def _model_label(name):
    # 'Grid A1.25 D06' -> 'α=1.25 D=6'
    import re
    m = re.match(r"Grid A([\d.]+) D(\d+)", str(name))
    return f"α={float(m.group(1)):.2f} D={int(m.group(2))}" if m else str(name)


def _one_orbit_slice(t, alt):
    # one full revolution between mean-altitude crossings (same phase), as in plot_single()
    alt_centered = alt - np.mean(alt)
    crossings = np.where(np.diff(np.sign(alt_centered)))[0]
    if len(crossings) >= 3:
        return crossings[0], crossings[2]
    return 0, len(t) - 1


def plot_motivation_variable(orbit_logs, static_battery_wh, static_logs, cfg, output_dir,
                             filename="MOTIVATION_variable.pdf", static_label=None):
    """
    Two-pane motivation figure. Top: one revolution of altitude and ground-track speed (orbit_logs,
    typically eLEO). Bottom: battery trace of a static single-model deployment (static_battery_wh, sampled
    on static_logs['time_rel'], with static_logs['is_lit'] for sunlight shading) against the
    disable / enable thresholds of cfg. Nominal trace: no degradation marker.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })
    set_plot_style()

    COLOR_ORBIT = '#861F41'  # Hokie maroon
    COLOR_SPEED = '#E5751F'  # Hokie orange

    fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(3.5, 4.6), gridspec_kw={'hspace': 0.95, 'height_ratios': [1, 1]})

    # --- Top: one orbit of altitude & ground-track speed ---
    t = np.array(orbit_logs['time_rel'])
    alt = np.array(orbit_logs['alt_km'])
    spd = np.array(orbit_logs['speed_km_s'])
    i0, i1 = _one_orbit_slice(t, alt)
    ts = t[i0:i1] - t[i0]

    line1, = ax1.plot(ts, alt[i0:i1], color=COLOR_ORBIT, linewidth=1.5, label='Altitude')
    ax1.set_ylabel('Orbital Altitude (km)', color=COLOR_ORBIT, fontsize=9)
    ax1.tick_params(axis='y', labelcolor=COLOR_ORBIT, labelsize=8)
    ax1.tick_params(axis='x', labelsize=8)
    ax1.set_xlabel('One Orbit Revolution (s)', fontsize=9)
    ax1.set_title('Variable Processing Deadline', fontsize=10, fontweight='normal')
    ax2 = ax1.twinx()
    line2, = ax2.plot(ts, spd[i0:i1], color=COLOR_SPEED, linewidth=1.5, linestyle='--', label='Ground-track speed')
    # single-line label: the two-line version could be clipped to "Ground-track" when scaled
    ax2.set_ylabel('Ground-track speed (km/s)', color=COLOR_SPEED, fontsize=8.5)
    ax2.tick_params(axis='y', labelcolor=COLOR_SPEED, labelsize=8)
    for ax in (ax1, ax2):
        ax.grid(False)
        ax.spines['top'].set_visible(False)
    ax1.legend([line1, line2], [line1.get_label(), line2.get_label()], loc='upper center',
               bbox_to_anchor=(0.5, -0.38), ncol=2, frameon=False, fontsize=8)

    # --- Bottom: static deployment battery ---
    tb = np.array(static_logs['time_rel'])
    batt = np.array(static_battery_wh)
    lit = np.array(static_logs['is_lit'])
    lock_limit = cfg['battery_capacity_wh'] * cfg['compute_disable_pct']
    resume_limit = cfg['battery_capacity_wh'] * cfg['compute_enable_pct']

    h_b, = ax3.plot(tb, batt, color=COLOR_ORBIT, linewidth=1.5,
                    label='Battery Charge' if static_label is None else f'Battery ({static_label})')
    h_d = ax3.axhline(lock_limit, color='#51c29b', linestyle=':', linewidth=1.0, label='Disable Threshold')
    h_e = ax3.axhline(resume_limit, color='#cd1d5b', linestyle='--', linewidth=1.0, label='Enable Threshold')
    # darker fill plus hatching so the sunlit spans survive grayscale printing
    h_s = ax3.fill_between(tb, 0, 1, where=(lit > 0.5), transform=ax3.get_xaxis_transform(),
                           facecolor='#F2C14E', alpha=0.5, hatch='///', edgecolor='#9A7000',
                           linewidth=0.0, label='Sunlight')
    ax3.set_title('Dynamic Energy Constraints', fontsize=10, fontweight='normal')
    ax3.xaxis.set_major_locator(plt.MultipleLocator(5000))
    ax3.set_xlabel('Mission Time (s)', fontsize=9)
    ax3.set_ylabel('Battery (Wh)', fontsize=9)
    ax3.tick_params(axis='both', labelsize=8)
    ax3.grid(False)
    ax3.spines['top'].set_visible(False)
    ax3.spines['right'].set_visible(False)
    ax3.legend([h_b, h_d, h_e, h_s], [h.get_label() for h in (h_b, h_d, h_e, h_s)], loc='upper center',
               bbox_to_anchor=(0.5, -0.32), ncol=2, frameon=False, fontsize=8)

    save_path = Path(output_dir) / filename
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()
    return save_path


def plot_case_eval(logs, naive_states, title, output_dir, filename, baselines, xlim=None, annotate=None,
                   ylabel='Correct Inferences /\nEpoch', demand_label='Inference\nDemand',
                   sel_title='RADMA Selections', spread_colors=False):
    """
    Paper-style case-study figure: correct inferences per epoch for RADMA (colored by selected model),
    the static baselines in `baselines` ([(naive_state_key, label, color[, linestyle])]), and the demand envelope.
    annotate: 'apsides' (mark lowest/highest demand: apoapsis/periapsis) or 'eclipse' (mark eclipse entry
    and the first static-baseline disable / re-enable inside the window), or None.
    spread_colors: re-space the magma colors over only the models RADMA selects inside the plotted window,
    so neighbouring selections (e.g. alpha=1.00 D=2 vs D=4) are easier to tell apart.
    """
    import re
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix"
    })
    set_plot_style()

    t = np.array(logs['time_rel'])
    demand = np.array(logs['demand_infs'])
    lo, hi = xlim if xlim else (t[0], t[-1])
    win = (t >= lo) & (t <= hi)

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    ax.fill_between(t, 0, demand, color='tab:gray', alpha=0.10)
    h_dem, = ax.plot(t, demand, color='tab:gray', linestyle=':', linewidth=1.5, label=demand_label)

    base_handles = []
    for key, label, color, *rest in baselines:
        if key not in naive_states:
            continue
        cum = np.array(naive_states[key]['logs_cum_correct'])
        step = np.concatenate(([cum[0]], np.diff(cum)))
        # drawn above RADMA (zorder 3) so a dashed baseline stays visible where RADMA runs the same model
        h, = ax.plot(t, step, color=color, linewidth=1.5, label=label, linestyle=rest[0] if rest else '-',
                     zorder=3 if rest else None)
        base_handles.append(h)

    throughput = np.array(logs['throughput_infs'])
    accuracy = np.nan_to_num(np.array(logs['avg_accuracy']), nan=0.0)
    labels = [_model_label(m) for m in logs['model_name']]
    color_dict = _get_model_colors(logs['model_name'])
    color_dict.update({_model_label(k): v for k, v in list(color_dict.items())})
    # models that actually appear inside the plotted window
    shown = set(np.array(labels)[win & (throughput > 0)])
    if spread_colors:
        shown_sorted = sorted((l for l in shown if l.startswith('α=')), key=lambda l: [float(x) for x in re.findall(r'[\d.]+', l)])
        for l, v in zip(shown_sorted, np.linspace(0.12, 0.88, len(shown_sorted)) if len(shown_sorted) > 1 else [0.5]):
            color_dict[l] = plt.get_cmap('magma')(v)
    handles_dyn, labels_dyn = _plot_segmented_line(ax, t, throughput * accuracy, labels, color_dict,
                                                   ylabel=ylabel)
    sel = [(h, l) for h, l in zip(handles_dyn, labels_dyn) if l in shown]

    ymax = float(np.max(demand[win])) if win.any() else float(np.max(demand))
    if annotate == 'apsides' and win.any():
        idx = np.where(win)[0]
        k_lo = idx[np.argmin(demand[idx])]
        k_hi = idx[np.argmax(demand[idx])]
        ax.annotate('Apoapsis\n(Low Demand)', xy=(t[k_lo], demand[k_lo]), xytext=(t[k_lo], demand[k_lo] + 0.35 * ymax),
                    ha='center', fontsize=8, arrowprops=dict(arrowstyle='->', color='black', lw=1.0))
        ax.annotate('Periapsis\n(High Demand)', xy=(t[k_hi], demand[k_hi]), xytext=(t[k_hi] + 0.12 * (hi - lo), demand[k_hi] * 0.92),
                    ha='left', fontsize=8, arrowprops=dict(arrowstyle='->', color='black', lw=1.0))
    elif annotate == 'eclipse':
        lit = np.array(logs['is_lit']) > 0.5
        ent = np.where(lit[:-1] & ~lit[1:] & win[1:])[0]
        if len(ent):
            te = t[ent[0] + 1]
            ax.axvline(te, color='dimgray', linestyle='--', linewidth=1.0)
            ax.text(te + 0.02 * (hi - lo), 0.97 * ymax, 'Satellite\nEnters\nEclipse', fontsize=8, va='top',
                    bbox=dict(boxstyle='square', fc='lightgray', ec='dimgray', alpha=0.9))
        for key, label, color, *_ in baselines:
            if key not in naive_states:
                continue
            cum = np.array(naive_states[key]['logs_cum_correct'])
            step = np.concatenate(([cum[0]], np.diff(cum)))
            on = step > 0
            offs = np.where(on[:-1] & ~on[1:] & win[1:])[0]
            if len(offs):
                k = offs[0]
                ax.annotate('Static model\nhits disable\nthreshold', xy=(t[k], step[k]), xytext=(t[k] - 0.42 * (hi - lo), 0.12 * ymax),
                            fontsize=7, color=color, arrowprops=dict(arrowstyle='->', color=color, lw=1.0),
                            bbox=dict(boxstyle='square', fc='white', ec=color, alpha=0.9))
                back = np.where(~on[k + 1:-1] & on[k + 2:] & win[k + 2:])[0]
                if len(back):
                    kb = k + 2 + back[0]
                    ax.annotate('Re-enabled at\nenable threshold', xy=(t[kb], step[kb]), xytext=(t[kb] - 0.35 * (hi - lo), 0.55 * ymax),
                                fontsize=7, color=color, arrowprops=dict(arrowstyle='->', color=color, lw=1.0),
                                bbox=dict(boxstyle='square', fc='white', ec=color, alpha=0.9))
            break

    ax.set_xlim(lo, hi)
    ax.set_ylim(0, ymax * 1.08)
    ax.set_xlabel('Mission Time (s)', fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.tick_params(axis='both', labelsize=8)
    ax.set_title(title, fontsize=10, fontweight='normal')
    ax.grid(False)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    leg1 = ax.legend([h for h, _ in sel], [l for _, l in sel], title=sel_title, loc='upper left',
                     bbox_to_anchor=(-0.05, -0.2), ncol=1 if len(sel) <= 4 else 2, frameon=True,
                     facecolor='#ececec', edgecolor='black', fontsize=7, title_fontsize=8)
    ax.add_artist(leg1)
    ax.legend([h_dem] + base_handles, [h_dem.get_label()] + [h.get_label() for h in base_handles],
              loc='upper left', bbox_to_anchor=(0.86 if len(sel) > 4 else 0.62, -0.2), frameon=False, fontsize=7)

    save_path = Path(output_dir) / filename
    plt.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close()
    return save_path
