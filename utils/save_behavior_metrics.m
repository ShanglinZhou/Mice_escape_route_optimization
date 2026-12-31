function save_behavior_metrics(cfg, mode)
%SAVE_BEHAVIOR_METRICS Compute trial-group behavior metrics and save behavior.mat.
%   save_behavior_metrics(cfg, mode) loads seed training data for one mode,
%   compares cfg.trial_groups, and writes behavior.mat for multi-mode plots.

    if nargin < 1 || isempty(cfg)
        cfg = project_cfg();
    end
    if nargin < 2 || isempty(mode)
        mode = cfg.mode;
    end
    mode = string(mode);

    seeds = cfg.seeds;
    num_seeds = length(seeds);
    trial_groups = cfg.trial_groups;
    num_groups = length(trial_groups);
    group_names = cell(1, num_groups);
    for gi = 1:num_groups
        group_names{gi} = sprintf('Trials %d-%d', trial_groups{gi}(1), trial_groups{gi}(end));
    end

    success_rate_data = nan(num_seeds, num_groups);
    mean_escape_duration_data = nan(num_seeds, num_groups);
    mean_path_efficiency_data = nan(num_seeds, num_groups);
    mean_total_distance_data = nan(num_seeds, num_groups);

    fprintf('Computing behavior metrics for mode %s (%d seeds)...\n', mode, num_seeds);
    for s_idx = 1:num_seeds
        seed = seeds(s_idx);
        loadfile = cfg.loadpath + mode + "/seed" + num2str(seed) + "_training_data.mat";
        if ~isfile(loadfile)
            warning('File not found: %s. Skipping seed %d.', loadfile, seed);
            continue;
        end

        metrics_table = compute_all_trajectory_metrics(loadfile, cfg.success_threshold_s, false);
        for g_idx = 1:num_groups
            group_trials = trial_groups{g_idx};
            valid_trials = group_trials(group_trials <= height(metrics_table));
            if isempty(valid_trials)
                warning('No valid trials for seed %d, group %d', seed, g_idx);
                continue;
            end
            group_data = metrics_table(valid_trials, :);
            success_rate_data(s_idx, g_idx) = sum(group_data.success) / length(valid_trials) * 100;
            mean_escape_duration_data(s_idx, g_idx) = nanmean(group_data.escape_duration_sec);
            mean_path_efficiency_data(s_idx, g_idx) = nanmean(group_data.path_efficiency);
            mean_total_distance_data(s_idx, g_idx) = nanmean(group_data.total_distance_cm);
        end
    end

    metrics_names = {'Success Rate (%)', 'Escape Duration (s)', 'Path Efficiency', 'Total Distance (cm)'};
    all_metrics_data = cat(3, success_rate_data, mean_escape_duration_data, ...
                             mean_path_efficiency_data, mean_total_distance_data);
    p_values = nan(1, 4);

    for m_idx = 1:4
        metric_data = all_metrics_data(:, :, m_idx);
        if num_groups == 2
            group1_data = metric_data(:, 1);
            group2_data = metric_data(:, 2);
            valid_idx = ~isnan(group1_data) & ~isnan(group2_data);
            group1_valid = group1_data(valid_idx);
            group2_valid = group2_data(valid_idx);
            if length(group1_valid) >= 3
                if strcmp(cfg.stat_test_method_behavior, 'signrank')
                    p_values(m_idx) = signrank(group1_valid, group2_valid);
                else
                    [~, p_values(m_idx)] = ttest(group1_valid, group2_valid);
                end
            end
        end
    end

    results_file = cfg.loadpath + mode + "/behavior.mat";
    save(results_file, 'success_rate_data', 'mean_escape_duration_data', ...
        'mean_path_efficiency_data', 'mean_total_distance_data', ...
        'seeds', 'trial_groups', 'group_names', 'p_values', 'metrics_names');
    fprintf('Saved %s\n', results_file);
end
