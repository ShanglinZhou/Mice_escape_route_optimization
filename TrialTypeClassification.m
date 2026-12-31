clear;clc
% close all

% ==================== Configuration ====================
cfg = project_cfg();

rnn_postfix = cfg.rnn_postfix;
agent_postfix = cfg.agent_postfix;
mode = cfg.mode;  % 'normal' or 'suppressCCK' or 'suppressDA2CCK'

loadpath = cfg.loadpath;

% Define trial range to analyze
trial_range = cfg.trial_range;

% Define seeds to analyze
seeds = cfg.seeds;
num_seeds = length(seeds);

% Success threshold
success_threshold_s = cfg.success_threshold_s;

% ==================== Load and Process Data ====================
fprintf('Loading data for trials %d-%d across %d seeds...\n', trial_range(1), trial_range(end), num_seeds);

% Storage for all trials data
all_success_trials = [];  % nx4: [seed_id, trial_id, duration, path_eff, distance]
all_failed_trials = [];

% Load and extract trials
for s_idx = 1:num_seeds
    seed = seeds(s_idx);
    load_prefix = loadpath + mode + "/seed" + num2str(seed);
    loadfile = load_prefix + "_training_data.mat";
    
    if ~isfile(loadfile)
        warning('File not found: %s. Skipping seed %d.', loadfile, seed);
        continue;
    end
    
    % Compute metrics for all trajectories
    metrics_table = compute_all_trajectory_metrics(loadfile, success_threshold_s, false);
    
    % Extract trials within specified range
    valid_trials = trial_range(trial_range <= height(metrics_table));
    
    if isempty(valid_trials)
        warning('No valid trials in range for seed %d', seed);
        continue;
    end
    
    % Extract metrics for valid trials
    for t_idx = valid_trials
        trial_success = metrics_table.success(t_idx);
        trial_escape = metrics_table.escape_duration_sec(t_idx);
        trial_path_eff = metrics_table.path_efficiency(t_idx);
        trial_distance = metrics_table.total_distance_cm(t_idx);
        
        % Skip if any metric is NaN
        if isnan(trial_success) || isnan(trial_escape) || isnan(trial_path_eff) || isnan(trial_distance)
            continue;
        end
        
        if trial_success == 1 
            all_success_trials = [all_success_trials; seed, t_idx, trial_escape, trial_path_eff, trial_distance];
        else
            all_failed_trials = [all_failed_trials; seed, t_idx, trial_escape, trial_path_eff, trial_distance];
        end
    end
end

fprintf('Loaded %d success trials and %d failed trials.\n', size(all_success_trials, 1), size(all_failed_trials, 1));

% ==================== Classification: Efficient vs Non-efficient ====================
fprintf('\n=== Classifying Success Trials ===\n');

% Calculate means across all success trials
mean_duration = nanmean(all_success_trials(:, 3));
mean_path_eff = nanmean(all_success_trials(:, 4));
mean_distance = nanmean(all_success_trials(:, 5));

fprintf('Success Trial Statistics:\n');
fprintf('  Mean escape duration: %.2f s\n', mean_duration);
fprintf('  Mean path efficiency: %.3f\n', mean_path_eff);
fprintf('  Mean total distance: %.1f cm\n', mean_distance);

% Classification criteria:
% Efficient: duration <= mean AND path_efficiency >= 0.8
% Non-efficient: NOT (efficient)
efficient_mask = (all_success_trials(:, 3) <= mean_duration) & (all_success_trials(:, 4) >= 0.8);
efficient_trials = all_success_trials(efficient_mask, :);
non_efficient_trials = all_success_trials(~efficient_mask, :);

fprintf('\nClassification Results:\n');
fprintf('  Efficient trials: %d (%.1f%%)\n', size(efficient_trials, 1), ...
    size(efficient_trials, 1) / size(all_success_trials, 1) * 100);
fprintf('  Non-efficient trials: %d (%.1f%%)\n', size(non_efficient_trials, 1), ...
    size(non_efficient_trials, 1) / size(all_success_trials, 1) * 100);

% ==================== Save Results ====================
results_file = sprintf('%s%s/TrialEfficiency_%dto%d.mat', loadpath, mode, trial_range(1), trial_range(end));
mkdir_if_needed = fileparts(results_file);
if ~exist(mkdir_if_needed, 'dir')
    mkdir(mkdir_if_needed);
end

save(results_file, 'efficient_trials', 'non_efficient_trials', 'all_success_trials', ...
    'mean_duration', 'mean_path_eff');

fprintf('\n=== Results saved to: %s ===\n', results_file);
