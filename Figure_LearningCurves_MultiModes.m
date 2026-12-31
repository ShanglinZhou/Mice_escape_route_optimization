clear; clc;
% close all;

% Load centralized configuration
cfg = project_cfg();

% Specify modes to compare (adjust as needed)
modes = ["normal", "suppressCCK", "suppressDA2CCK"]; % e.g., ["normal", "suppressCCK", "suppressDA2CCK"]
% Base path where reward_list_all files are saved
basepath = fullfile("agent_trained", cfg.rnn_postfix);

% Figure setup
figure; hold on;
colors = lines(numel(modes)); % default palette (fallback)

for i = 1:numel(modes)
    mode_i = modes(i);
    % Load reward_list_all for this mode (seeds are inclusive, e.g. 0-19)
    filepath = fullfile(basepath, mode_i, sprintf('reward_list_all_seed%d-%d.mat', cfg.seeds(1), cfg.seeds(end)));
    if ~isfile(filepath)
        warning('Reward file not found for mode %s: %s', mode_i, filepath);
        continue;
    end
    S = load(filepath);
    if ~isfield(S, 'reward_list_all')
        warning('File %s does not contain variable reward_list_all; skipping.', filepath);
        continue;
    end
    arr = S.reward_list_all; % shape: [n_seeds x n_episodes], padded with NaN

    % Mean + SEM across seeds (ignore NaNs)
    mean_curve = mean(arr, 1, 'omitnan');
    counts = sum(~isnan(arr), 1);
    sem_curve = std(arr, 0, 1, 'omitnan') ./ sqrt(max(1, counts));

    % Restrict display to configured episode range
    ep_idx = cfg.trial_range(:)';
    ep_idx = ep_idx(ep_idx <= numel(mean_curve));
    if isempty(ep_idx)
        warning('No episodes within cfg.trial_range for mode %s; skipping.', mode_i);
        continue;
    end
    x = ep_idx;
    mean_s = mean_curve(ep_idx);
    sem_s  = sem_curve(ep_idx);
    % Determine color from cfg.mode_colors if available, else fallback
    color_i = colors(i,:);
    try
        mc = cfg.mode_colors;
        key = char(mode_i);
        if isfield(mc, key)
            color_i = mc.(key);
        end
    catch
        % fallback to default palette
    end
    % Plot mean with SEM as error bars
    h = errorbar(x, mean_s, sem_s, '-o', 'Color', color_i, 'LineWidth', 1, 'CapSize', 8);
    h.DisplayName = char(mode_i);  % Add legend label

end

xlabel('Trial numbers');
ylabel('Reward');
legend('Location', 'best', 'Box', 'off');

% Apply ticks based on configured trial range (e.g., 1-8)
ax = gca;
yr = ylim(ax);
xticks(ax, [2,4,6,8])
yticks(ax, [4,6,8])
% xticks(ax, cfg.trial_range);
% yticks(ax, linspace(round(yr(1)), round(yr(2))+1, 4));
