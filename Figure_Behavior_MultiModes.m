clear; clc;
% close all;

% ==================== Configuration ====================
cfg = project_cfg();

% Modes to compare
modes = ["normal", "suppressCCK", "suppressDA2CCK"];
num_modes = length(modes);

% Metric names and labels
metrics_names = {'Success Rate', 'Escape Duration', 'Path Efficiency', 'Total Distance'};
ylabels_text = {'Shelter-reaching rate  (%)', 'Escape duration (s)',...
                'Path efficiency', 'Total distance (cm)'};

fprintf('Loading behavior data for %d modes...\n', num_modes);

% Pre-allocate storage for all data
% Structure: [seeds x 6] where columns are:
% 1-2: normal (trial1-4, trial5-8)
% 3-4: suppressCCK (trial1-4, trial5-8)
% 5-6: suppressDA2CCK (trial1-4, trial5-8)

all_success_rate = [];
all_escape_duration = [];
all_path_efficiency = [];
all_total_distance = [];

group_labels = {};
p_values_all = nan(num_modes, 4); % store p-values for each mode and metric

for m_idx = 1:num_modes
    mode = modes(m_idx);
    loadfile = cfg.loadpath + mode + "/behavior.mat";
    
    if ~isfile(loadfile)
        warning('File not found: %s. Skipping mode %s.', loadfile, mode);
        continue;
    end
    
    S = load(loadfile, 'success_rate_data', 'mean_escape_duration_data', ...
        'mean_path_efficiency_data', 'mean_total_distance_data', 'p_values');
    
    % S.success_rate_data is [num_seeds x 2] (trial1-4, trial5-8)
    all_success_rate = [all_success_rate, S.success_rate_data];
    all_escape_duration = [all_escape_duration, S.mean_escape_duration_data];
    all_path_efficiency = [all_path_efficiency, S.mean_path_efficiency_data];
    all_total_distance = [all_total_distance, S.mean_total_distance_data];
    
    % Store p-values
    p_values_all(m_idx, :) = S.p_values;
    
    % Generate labels
    group_labels{end+1} = '1-4';
    group_labels{end+1} = '5-8';
    
    fprintf('  Loaded %s: %d seeds\n', mode, size(S.success_rate_data, 1));
end

all_data = cat(3, all_success_rate, all_escape_duration, ...
    all_path_efficiency, all_total_distance);

fprintf('\nData loading complete!\n\n');

%%
% Manual y-axis limits and ticks for each metric
% Format: [metric_idx] = struct('ylim', [min max], 'yticks', [tick1 tick2 ...])
y_axis_config = struct();
y_axis_config(1).ylim = [-30 140];
y_axis_config(1).yticks = [0 40 80 120];
y_axis_config(2).ylim = [0 30];
y_axis_config(2).yticks = [5 15 25];
y_axis_config(3).ylim = [0 1.2];
y_axis_config(3).yticks = [0.2 0.6 1.];
y_axis_config(4).ylim = [0 750];
y_axis_config(4).yticks = [100 300 500 700];
% ==================== Bar Plot Visualization ====================
fig2 = figure('Name', 'Behavior Comparison - Bar Plots', 'Position', [50 50 1600 900]);
bar_positions = cell(4, 1);
% Panel order: success, duration, distance, efficiency
plot_metric_idx = [1, 2, 4, 3];

for plot_idx = 1:4
    m_idx = plot_metric_idx(plot_idx);
    ax = subplot(2, 2, plot_idx);
    hold(ax, 'on');
    
    metric_data = all_data(:, :, m_idx);
   
    % Prepare box plot data with equal spacing
    % Collect all data points and their group indices
    box_plot_data = [];
    box_plot_groups = [];
    group_positions = [];
    group_idx = 1;
    
    for col_idx = 1:size(metric_data, 2)
        group_values = metric_data(:, col_idx);
        valid_values = group_values(~isnan(group_values));
        box_plot_data = [box_plot_data; valid_values(:)];
        box_plot_groups = [box_plot_groups; repmat(group_idx, length(valid_values), 1)];
        group_positions = [group_positions, group_idx];
        group_idx = group_idx + 1;
    end
    
    % Create boxplot
    h = boxplot(ax, box_plot_data, box_plot_groups, 'Positions', group_positions, 'Colors', 'k', 'Widths', 0.5, 'Symbol', '');
    set(h, 'LineWidth', 1.5);
    
    % Hide box outlines and fill with colors
    boxes = findobj(ax, 'Tag', 'Box');
    set(boxes, 'Visible', 'off');
    
    % Fill boxes with mode colors
    for box_idx = 1:length(boxes)
        box_obj = boxes(box_idx);
        xdata = get(box_obj, 'XData');
        ydata = get(box_obj, 'YData');
        
        % Determine which mode this box belongs to based on x position
        x_center = mean(xdata);
        mode_idx = ceil(x_center / 2);  % Every 2 boxes belong to the same mode
        
        if mode_idx >= 1 && mode_idx <= num_modes
            mode_color = cfg.mode_colors.(modes(mode_idx));
            patch(ax, xdata, ydata, mode_color, 'FaceAlpha', 1, 'EdgeColor', 'none');
        end
    end
    
    % Redraw median lines on top to ensure they are pure black
    medians = findobj(ax, 'Tag', 'Median');
    for i = 1:length(medians)
        uistack(medians(i), 'top');
        set(medians(i), 'Color', 'k', 'LineWidth', 2);
    end
    
    % Add data points with jitter (all points without outlier distinction)
    for col_idx = 1:size(metric_data, 2)
        group_values = metric_data(:, col_idx);
        valid_values = group_values(~isnan(group_values));
        n_valid = length(valid_values);
        
        if n_valid > 0
            % Use equally spaced positions
            x_center = col_idx;
            
            % Plot all points with jitter (no outlier distinction)
            jitter = 0.25 * (rand(n_valid, 1) - 0.5);
            x_jittered = x_center + jitter;
            scatter(ax, x_jittered, valid_values, 20, 'k', 'o', 'LineWidth', 0.25);
        end
    end
    
    % Add significance annotations
    all_values = [];
    for g = 1:size(metric_data, 2)
        group_values = metric_data(:, g);
        valid_values = group_values(~isnan(group_values));
        all_values = [all_values; valid_values(:)];
    end
    y_max = max(all_values) * 1.05;
    
    for mode_idx = 1:num_modes
        p_val = p_values_all(mode_idx, m_idx);
        if ~isnan(p_val)
            % Two boxes per mode
            x_pos1 = (mode_idx - 1) * 2 + 1;
            x_pos2 = (mode_idx - 1) * 2 + 2;
            y_pos = y_max;
            
            % Draw significance line
            plot(ax, [x_pos1, x_pos2], [y_pos, y_pos], 'k-', 'LineWidth', 0.5);
            
            % Add p-value text
            sig_text = get_p_value_text(p_val);
            text(ax, (x_pos1 + x_pos2) / 2, y_pos * 1.05, sig_text, ...
                'HorizontalAlignment', 'center', 'FontSize', 6);
        end
    end
    
    % Set x-axis labels
    xtick_positions = [];
    xtick_labels = {};
    for mode_idx = 1:num_modes
        xtick_positions = [xtick_positions, (mode_idx-1)*2+1, (mode_idx-1)*2+2];
        xtick_labels{end+1} = '1-4';
        xtick_labels{end+1} = '5-8';
    end
    
    set(ax, 'XTick', xtick_positions, 'XTickLabel', xtick_labels);
    xlim(ax, [0.5, size(metric_data, 2) + 0.5]);
    box(ax, "off")

    % Formatting
    ylabel(ax, ylabels_text{m_idx});
    
    % Apply manual y-axis limits and ticks
    ylim(ax, y_axis_config(m_idx).ylim);
    yticks(ax, y_axis_config(m_idx).yticks);
end

fprintf('Bar plot figure created successfully!\n');

%% ==================== Save Raw Data Points to Excel ====================
% Export the exact points used for plotting across modes and groups
xlsx_file = cfg.loadpath + "behavior_multi_raw_points.xlsx";
sheet_names = {'SuccessRate','EscapeDuration','PathEfficiency','TotalDistance'};

% Determine seed labels from cfg if available; otherwise use indices
if isfield(cfg, 'seeds')
    seeds = cfg.seeds(:);
else
    seeds = (1:size(all_data,1)).';
end
num_seeds = size(all_data, 1);
num_groups = size(all_data, 2); % should be 2 per mode

for m_idx = 1:4
    metric_data = all_data(:, :, m_idx);

    mode_col = {};
    group_within_mode_col = [];
    group_label_col = {};
    global_group_index_col = [];
    seed_col = [];
    value_col = [];

    for col_idx = 1:num_groups
        % Map global group index to mode and within-mode group
        mode_idx = ceil(col_idx / 2);
        group_within = 1 + mod(col_idx-1, 2); % 1 for 1-4, 2 for 5-8
        mode_name = char(modes(mode_idx));
        grp_label = group_labels{col_idx};

        for s_idx = 1:num_seeds
            val = metric_data(s_idx, col_idx);
            if ~isnan(val)
                mode_col{end+1,1} = mode_name; %#ok<AGROW>
                group_within_mode_col(end+1,1) = group_within; %#ok<AGROW>
                group_label_col{end+1,1} = grp_label; %#ok<AGROW>
                global_group_index_col(end+1,1) = col_idx; %#ok<AGROW>
                seed_col(end+1,1) = seeds(min(s_idx, numel(seeds))); %#ok<AGROW>
                value_col(end+1,1) = val; %#ok<AGROW>
            end
        end
    end

    T = table(mode_col, group_within_mode_col, group_label_col, ...
              global_group_index_col, seed_col, value_col, ...
              'VariableNames', {'Mode','GroupWithinMode','GroupLabel', ...
                                'GlobalGroupIndex','Seed','Value'});
    writetable(T, xlsx_file, 'Sheet', sheet_names{m_idx});
end
fprintf('Raw data points (multi-modes) saved to: %s\n', xlsx_file);



