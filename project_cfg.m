function cfg = project_cfg(overrides)
%PROJECT_CFG Centralized configuration for MATLAB analysis/figure scripts.
%   cfg = project_cfg() returns a struct with default parameters.
%   cfg = project_cfg(struct(...)) overrides fields (shallow merge).
%
% Keeping these in one place avoids editing multiple Figure_*.m scripts.

    if nargin < 1
        overrides = struct();
    end

    % -------------------- Core experiment selectors --------------------
    % Short folder names keep Windows paths under MAX_PATH.
    % final RNN: batch_size=64, P_rec=0.5, sigma=0.02, seeds 0-19
    % final agent: Alpha=0.1, Lambda=0.6, EpsilonMax/Min=0.3/0.1
    cfg.rnn_postfix   = "final";
    cfg.agent_postfix = "final";
    cfg.mode          = "normal";  % 'normal' | 'suppressCCK' | 'suppressDA2CCK' | ...

    % -------------------- Analysis ranges --------------------
    cfg.seeds = 0:19;
    cfg.check_seed = 2;
    % Behavior grouping (used by Figure_Behavior_MultiModes.m)
    cfg.trial_groups = {
        1:4;
        5:8
    };

    % Trial efficiency analysis range (used by TrialTypeClassification and neural activity scripts)
    cfg.trial_range = 1:8;

    % Success threshold used by trajectory metrics
    cfg.success_threshold_s = 7;

    % -------------------- Derived paths --------------------
    cfg.loadpath = "agent_trained/" + cfg.rnn_postfix + "/";

    % -------------------- Optional per-figure defaults --------------------
    % Stats choice differs between scripts; keep defaults here and allow override.
    cfg.stat_test_method_behavior = 'signrank'; % 'signrank' or 'ttest'

    % Neural activity analysis defaults
    cfg.stat_test_method_neural = 'ranksum'; % 'ranksum' or 'ttest2'
    cfg.baseline_correction = 1;
    cfg.window_pre_s = 2;
    cfg.window_post_s = 3;
    cfg.pre_norm_bins = 20;

    % -------------------- Mode colors for plots --------------------
    % Define RGB colors per mode for consistent visualization
    cfg.mode_colors = struct();
    cfg.mode_colors.normal          = [128 128 128]/255.; % gray
    cfg.mode_colors.suppressCCK     = [250 180 0]/255.; % yellow
    cfg.mode_colors.suppressDA2CCK  = [96 25 134]/255.; % purple 

    % -------------------- Colors for trial type --------------------
    cfg.trial_type_colors = struct();
    cfg.trial_type_colors.eff = [102, 13, 145] / 255; % purple
    cfg.trial_type_colors.neff = [0, 117, 214] / 255; % blue
    
    % -------------------- Apply overrides --------------------
    cfg = apply_overrides(cfg, overrides);

    % Recompute derived values if overridden
    cfg.loadpath = "agent_trained/" + cfg.rnn_postfix + "/";
end

function cfg = apply_overrides(cfg, overrides)
    if isempty(overrides)
        return;
    end
    if ~isstruct(overrides)
        error('project_cfg:InvalidOverrides', 'overrides must be a struct');
    end
    f = fieldnames(overrides);
    for i = 1:numel(f)
        cfg.(f{i}) = overrides.(f{i});
    end
end
