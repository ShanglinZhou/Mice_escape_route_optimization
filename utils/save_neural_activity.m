function save_neural_activity(cfg)
%SAVE_NEURAL_ACTIVITY Compute efficient vs non-efficient neural activity and save it.
%   Requires TrialEfficiency_*.mat from TrialTypeClassification.

    if nargin < 1 || isempty(cfg)
        cfg = project_cfg();
    end

    cfg.stat_test_method = cfg.stat_test_method_neural;

    fprintf('Loading trial efficiency classification...\n');
    results_file = sprintf('%s%s/TrialEfficiency_%dto%d.mat', cfg.loadpath, cfg.mode, cfg.trial_range(1), cfg.trial_range(end));
    if ~isfile(results_file)
        error('Data file not found: %s\nPlease run TrialTypeClassification first.', results_file);
    end
    load(results_file, 'efficient_trials', 'non_efficient_trials');

    fprintf('\nAnalyzing neural activities for efficient vs non-efficient trials...\n');

    S.efficient_DA_auc = [];
    S.efficient_CCK_auc = [];
    S.non_eff_DA_auc = [];
    S.non_eff_CCK_auc = [];
    S.efficient_DA_traces = [];
    S.efficient_CCK_traces = [];
    S.non_eff_DA_traces = [];
    S.non_eff_CCK_traces = [];
    S.efficient_DA_pre_norm = [];
    S.efficient_CCK_pre_norm = [];
    S.non_eff_DA_pre_norm = [];
    S.non_eff_CCK_pre_norm = [];

    env_dt_ms = [];
    for seed = cfg.seeds
        load_prefix = cfg.loadpath + cfg.mode + "/seed" + num2str(seed);
        loadfile = load_prefix + "_training_data.mat";
        if ~isfile(loadfile), continue; end
        load(loadfile);

        slices.CCK = rnn_N_VTA+1 : rnn_N_VTA + rnn_N_vPAG*(1-rnn_P_inh_vPAG);
        slices.DA  = 1 : rnn_N_VTA*rnn_P_DA_VTA;
        dt_s = env_dt_ms/1000;
        pre_steps = floor(cfg.window_pre_s/dt_s);
        post_steps = floor(cfg.window_post_s/dt_s);

        trial_list_eff = efficient_trials(efficient_trials(:,1)==seed, :);
        trial_list_nef = non_efficient_trials(non_efficient_trials(:,1)==seed, :);

        S = process_trial_list(S, trial_list_eff, rnn_activities, trajectories, env_goal_center, env_goal_radius_cells, slices, pre_steps, post_steps, dt_s, cfg, true);
        S = process_trial_list(S, trial_list_nef, rnn_activities, trajectories, env_goal_center, env_goal_radius_cells, slices, pre_steps, post_steps, dt_s, cfg, false);
    end

    if isempty(env_dt_ms)
        error('No training data found for neural activity analysis.');
    end

    fprintf('Collected %d efficient and %d non-efficient trial AUCs.\n', length(S.efficient_DA_auc), length(S.non_eff_DA_auc));

    [p_CCK_auc, test_name_auc] = compare_groups(S.efficient_CCK_auc, S.non_eff_CCK_auc, cfg.stat_test_method);
    [p_DA_auc,  ~]             = compare_groups(S.efficient_DA_auc,  S.non_eff_DA_auc,  cfg.stat_test_method);
    fprintf('\n=== Peri-entry AUC (0-3s) ===\n');
    fprintf('CCK AUC: Efficient %.3f ± %.3f (n=%d) | Non-efficient %.3f ± %.3f (n=%d) -> %s p=%.4f %s\n', mean(S.efficient_CCK_auc), std(S.efficient_CCK_auc), length(S.efficient_CCK_auc), mean(S.non_eff_CCK_auc), std(S.non_eff_CCK_auc), length(S.non_eff_CCK_auc), test_name_auc, p_CCK_auc, get_p_value_text(p_CCK_auc));
    fprintf('DA  AUC: Efficient %.3f ± %.3f (n=%d) | Non-efficient %.3f ± %.3f (n=%d) -> %s p=%.4f %s\n', mean(S.efficient_DA_auc), std(S.efficient_DA_auc), length(S.efficient_DA_auc), mean(S.non_eff_DA_auc), std(S.non_eff_DA_auc), length(S.non_eff_DA_auc), test_name_auc, p_DA_auc, get_p_value_text(p_DA_auc));

    S.p_CCK_auc = p_CCK_auc;
    S.p_DA_auc = p_DA_auc;
    S.test_name_auc = test_name_auc;

    if ~isempty(S.efficient_DA_pre_norm) && ~isempty(S.non_eff_DA_pre_norm)
        t_norm = linspace(0,1,cfg.pre_norm_bins);
        eff_cck_auc_norm = trapz(t_norm, S.efficient_CCK_pre_norm, 2);
        non_cck_auc_norm = trapz(t_norm, S.non_eff_CCK_pre_norm, 2);
        eff_da_auc_norm  = trapz(t_norm, S.efficient_DA_pre_norm, 2);
        non_da_auc_norm  = trapz(t_norm, S.non_eff_DA_pre_norm, 2);
        [p_CCK_pre_auc, test_name_pre] = compare_groups(eff_cck_auc_norm, non_cck_auc_norm, cfg.stat_test_method);
        [p_DA_pre_auc,  ~]             = compare_groups(eff_da_auc_norm,  non_da_auc_norm,  cfg.stat_test_method);
        fprintf('\n=== Pre-entry normalized AUC (0-1) ===\n');
        fprintf('CCK AUC(0-1): Efficient %.3f ± %.3f (n=%d) | Non-efficient %.3f ± %.3f (n=%d) -> %s p=%.4f %s\n', mean(eff_cck_auc_norm), std(eff_cck_auc_norm), numel(eff_cck_auc_norm), mean(non_cck_auc_norm), std(non_cck_auc_norm), numel(non_cck_auc_norm), test_name_pre, p_CCK_pre_auc, get_p_value_text(p_CCK_pre_auc));
        fprintf('DA  AUC(0-1): Efficient %.3f ± %.3f (n=%d) | Non-efficient %.3f ± %.3f (n=%d) -> %s p=%.4f %s\n', mean(eff_da_auc_norm), std(eff_da_auc_norm), numel(eff_da_auc_norm), mean(non_da_auc_norm), std(non_da_auc_norm), numel(non_da_auc_norm), test_name_pre, p_DA_pre_auc, get_p_value_text(p_DA_pre_auc));

        S.eff_cck_auc_norm = eff_cck_auc_norm;
        S.non_cck_auc_norm = non_cck_auc_norm;
        S.eff_da_auc_norm = eff_da_auc_norm;
        S.non_da_auc_norm = non_da_auc_norm;
        S.p_CCK_pre_auc = p_CCK_pre_auc;
        S.p_DA_pre_auc = p_DA_pre_auc;
        S.test_name_pre = test_name_pre;
    else
        S.eff_cck_auc_norm = [];
        S.non_cck_auc_norm = [];
        S.eff_da_auc_norm = [];
        S.non_da_auc_norm = [];
        S.p_CCK_pre_auc = nan;
        S.p_DA_pre_auc = nan;
        S.test_name_pre = '';
    end

    S.cfg = cfg;
    S.time_vec = build_time_vec(cfg.window_pre_s, cfg.window_post_s, env_dt_ms/1000);
    S.colors_activity = [cfg.trial_type_colors.eff; cfg.trial_type_colors.neff];
    if ~isempty(S.efficient_DA_pre_norm)
        S.t_norm = linspace(0,1,cfg.pre_norm_bins);
    else
        S.t_norm = [];
    end

    save_file = sprintf('%s%s/NeuralActivity_eff_vs_neff_%dto%d.mat', cfg.loadpath, cfg.mode, cfg.trial_range(1), cfg.trial_range(end));
    save(save_file, '-struct', 'S');
    fprintf('\n=== Data saved to: %s ===\n\n', save_file);
end

function S = process_trial_list(S, trial_list, rnn_activities, trajectories, env_goal_center, env_goal_radius_cells, slices, pre_steps, post_steps, dt_s, cfg, isEff)
    for k = 1:size(trial_list,1)
        t_id = trial_list(k,2);
        if t_id>length(rnn_activities) || isempty(rnn_activities{t_id}) || isempty(trajectories{t_id}), continue; end
        act = rnn_activities{t_id}; traj = trajectories{t_id};
        entry = compute_entry_point(traj, env_goal_center, env_goal_radius_cells);
        if isempty(entry), continue; end
        [b_start, b_end, w_start, w_end] = build_windows(entry, pre_steps, post_steps, size(act,1));
        if w_end<=w_start, continue; end
        [DA_trace, CCK_trace] = mean_traces(act, slices);
        [bDA, bCCK] = baseline_vals(DA_trace, CCK_trace, b_start, b_end, cfg.baseline_correction);
        [win_DA, win_CCK] = peri_window_traces(DA_trace, CCK_trace, w_start, w_end, bDA, bCCK);
        expected_len = pre_steps + post_steps + 1;
        win_DA = pad_to_len(win_DA, expected_len);
        win_CCK = pad_to_len(win_CCK, expected_len);
        [DA_auc, CCK_auc] = post_entry_auc(DA_trace, CCK_trace, bDA, bCCK, entry, post_steps, dt_s);
        [pre_DA_norm, pre_CCK_norm] = pre_norm_resample(DA_trace, CCK_trace, entry, cfg.pre_norm_bins);
        if isEff
            S.efficient_DA_traces = [S.efficient_DA_traces; win_DA'];
            S.efficient_CCK_traces = [S.efficient_CCK_traces; win_CCK'];
            S.efficient_DA_auc = [S.efficient_DA_auc; DA_auc];
            S.efficient_CCK_auc = [S.efficient_CCK_auc; CCK_auc];
            if ~isempty(pre_DA_norm), S.efficient_DA_pre_norm = [S.efficient_DA_pre_norm; pre_DA_norm]; end
            if ~isempty(pre_CCK_norm), S.efficient_CCK_pre_norm = [S.efficient_CCK_pre_norm; pre_CCK_norm]; end
        else
            S.non_eff_DA_traces = [S.non_eff_DA_traces; win_DA'];
            S.non_eff_CCK_traces = [S.non_eff_CCK_traces; win_CCK'];
            S.non_eff_DA_auc = [S.non_eff_DA_auc; DA_auc];
            S.non_eff_CCK_auc = [S.non_eff_CCK_auc; CCK_auc];
            if ~isempty(pre_DA_norm), S.non_eff_DA_pre_norm = [S.non_eff_DA_pre_norm; pre_DA_norm]; end
            if ~isempty(pre_CCK_norm), S.non_eff_CCK_pre_norm = [S.non_eff_CCK_pre_norm; pre_CCK_norm]; end
        end
    end
end

function entry = compute_entry_point(traj, center, radius_cells)
    dist2goal = vecnorm(double(traj) - center, 2, 2);
    entry = find(dist2goal <= radius_cells, 1);
end

function [b_start, b_end, w_start, w_end] = build_windows(entry, pre_steps, post_steps, T)
    b_start = max(entry - pre_steps, 1);
    b_end   = max(entry - 1, b_start);
    w_start = b_start;
    w_end   = min(entry + post_steps, T);
end

function [DA_trace, CCK_trace] = mean_traces(act, slices)
    DA_trace  = mean(act(:, slices.DA),  2);
    CCK_trace = mean(act(:, slices.CCK), 2);
end

function [bDA, bCCK] = baseline_vals(DA_trace, CCK_trace, b_start, b_end, doBaseline)
    if doBaseline
        bDA  = mean(DA_trace(b_start:b_end));
        bCCK = mean(CCK_trace(b_start:b_end));
    else
        bDA = 0; bCCK = 0;
    end
end

function [win_DA, win_CCK] = peri_window_traces(DA_trace, CCK_trace, w_start, w_end, bDA, bCCK)
    win_DA  = DA_trace(w_start:w_end)  - bDA;
    win_CCK = CCK_trace(w_start:w_end) - bCCK;
end

function v = pad_to_len(v, L)
    if length(v) < L
        v = [v; nan(L - length(v), 1)];
    elseif length(v) > L
        v = v(1:L);
    end
end

function [DA_auc, CCK_auc] = post_entry_auc(DA_trace, CCK_trace, bDA, bCCK, entry, post_steps, dt_s)
    auc_start = entry;
    auc_end   = min(entry + post_steps, size(DA_trace,1));
    DA_adj    = DA_trace(auc_start:auc_end)  - bDA;
    CCK_adj   = CCK_trace(auc_start:auc_end) - bCCK;
    DA_auc    = sum(DA_adj)  * dt_s;
    CCK_auc   = sum(CCK_adj) * dt_s;
end

function [pre_DA_norm, pre_CCK_norm] = pre_norm_resample(DA_trace, CCK_trace, entry, bins)
    pre_end = entry-1;
    if pre_end < 1
        pre_DA_norm = [];
        pre_CCK_norm = [];
        return;
    end
    pre_DA  = DA_trace(1:pre_end);
    pre_CCK = CCK_trace(1:pre_end);
    t_target = linspace(0,1,bins);
    t_orig = linspace(0,1,numel(pre_DA));
    pre_DA_norm  = interp1(t_orig, pre_DA(:).',  t_target, 'linear');
    pre_CCK_norm = interp1(t_orig, pre_CCK(:).', t_target, 'linear');
end

function [p, name] = compare_groups(eff, neff, method)
    if strcmp(method,'ranksum')
        p = ranksum(eff, neff);
        name = 'Mann-Whitney U test';
    else
        [~, p] = ttest2(eff, neff);
        name = 'Independent t-test';
    end
end

function time_vec = build_time_vec(pre_s, post_s, dt_s)
    pre_steps = floor(pre_s/dt_s);
    post_steps = floor(post_s/dt_s);
    time_vec = (0:pre_steps+post_steps) * dt_s - pre_s;
end
