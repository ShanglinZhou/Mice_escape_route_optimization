clear; clc;
% close all

% ==================== Configuration ====================
cfg = project_cfg();

% Load saved data
fprintf('Loading neural activity data...\n');
load_file = sprintf('%s%s/NeuralActivity_eff_vs_neff_%dto%d.mat', cfg.loadpath, cfg.mode, cfg.trial_range(1), cfg.trial_range(end));
if ~isfile(load_file)
    save_neural_activity(cfg);
end
S = load(load_file);
fprintf('Data loaded successfully.\n');

% ==================== Remove Outliers ====================
% Outlier detection method: Median Absolute Deviation (MAD)
% For each dataset, outliers are identified as points that deviate
% significantly from the median. Specifically, a data point x is considered
% an outlier if:
%   |x - median(data)| > c * MAD(data)
% where MAD = median(|data - median(data)|) and c ≈ 2.9658 (default threshold)
% This corresponds to ~3 standard deviations for normally distributed data,
% but is more robust to non-normal distributions than z-score methods.
fprintf('\n=== Removing outliers from AUC data ===\n');

% Peri-entry AUC outlier removal
[S.efficient_CCK_auc_clean, idx_eff_cck] = remove_outliers(S.efficient_CCK_auc);
[S.non_eff_CCK_auc_clean, idx_neff_cck] = remove_outliers(S.non_eff_CCK_auc);
[S.efficient_DA_auc_clean, idx_eff_da] = remove_outliers(S.efficient_DA_auc);
[S.non_eff_DA_auc_clean, idx_neff_da] = remove_outliers(S.non_eff_DA_auc);

fprintf('CCK AUC: Removed %d/%d efficient outliers, %d/%d non-efficient outliers\n', ...
    sum(~idx_eff_cck), length(idx_eff_cck), sum(~idx_neff_cck), length(idx_neff_cck));
fprintf('DA AUC:  Removed %d/%d efficient outliers, %d/%d non-efficient outliers\n', ...
    sum(~idx_eff_da), length(idx_eff_da), sum(~idx_neff_da), length(idx_neff_da));

% Also filter corresponding traces
S.efficient_CCK_traces_clean = S.efficient_CCK_traces(idx_eff_cck, :);
S.non_eff_CCK_traces_clean = S.non_eff_CCK_traces(idx_neff_cck, :);
S.efficient_DA_traces_clean = S.efficient_DA_traces(idx_eff_da, :);
S.non_eff_DA_traces_clean = S.non_eff_DA_traces(idx_neff_da, :);

% Pre-entry normalized AUC outlier removal (if available)
if ~isempty(S.eff_cck_auc_norm) && ~isempty(S.non_cck_auc_norm)
    [S.eff_cck_auc_norm_clean, idx_eff_cck_pre] = remove_outliers(S.eff_cck_auc_norm);
    [S.non_cck_auc_norm_clean, idx_neff_cck_pre] = remove_outliers(S.non_cck_auc_norm);
    [S.eff_da_auc_norm_clean, idx_eff_da_pre] = remove_outliers(S.eff_da_auc_norm);
    [S.non_da_auc_norm_clean, idx_neff_da_pre] = remove_outliers(S.non_da_auc_norm);
    
    fprintf('Pre-entry CCK AUC: Removed %d/%d efficient outliers, %d/%d non-efficient outliers\n', ...
        sum(~idx_eff_cck_pre), length(idx_eff_cck_pre), sum(~idx_neff_cck_pre), length(idx_neff_cck_pre));
    fprintf('Pre-entry DA AUC:  Removed %d/%d efficient outliers, %d/%d non-efficient outliers\n', ...
        sum(~idx_eff_da_pre), length(idx_eff_da_pre), sum(~idx_neff_da_pre), length(idx_neff_da_pre));
    
    % Filter pre-entry traces
    S.efficient_CCK_pre_norm_clean = S.efficient_CCK_pre_norm(idx_eff_cck_pre, :);
    S.non_eff_CCK_pre_norm_clean = S.non_eff_CCK_pre_norm(idx_neff_cck_pre, :);
    S.efficient_DA_pre_norm_clean = S.efficient_DA_pre_norm(idx_eff_da_pre, :);
    S.non_eff_DA_pre_norm_clean = S.non_eff_DA_pre_norm(idx_neff_da_pre, :);
end

% ==================== Recompute Statistics ====================
fprintf('\n=== Recomputed Statistics (after outlier removal) ===\n');

% Peri-entry AUC
[p_CCK_auc_clean, test_name] = compare_groups(S.efficient_CCK_auc_clean, S.non_eff_CCK_auc_clean, S.cfg.stat_test_method_neural);
[p_DA_auc_clean, ~] = compare_groups(S.efficient_DA_auc_clean, S.non_eff_DA_auc_clean, S.cfg.stat_test_method_neural);
fprintf('CCK AUC: Efficient %.3f ± %.3f (n=%d) | Non-efficient %.3f ± %.3f (n=%d) -> %s p=%.4f %s\n', ...
    mean(S.efficient_CCK_auc_clean), std(S.efficient_CCK_auc_clean), length(S.efficient_CCK_auc_clean), ...
    mean(S.non_eff_CCK_auc_clean), std(S.non_eff_CCK_auc_clean), length(S.non_eff_CCK_auc_clean), ...
    test_name, p_CCK_auc_clean, get_p_value_text(p_CCK_auc_clean));
fprintf('DA  AUC: Efficient %.3f ± %.3f (n=%d) | Non-efficient %.3f ± %.3f (n=%d) -> %s p=%.4f %s\n', ...
    mean(S.efficient_DA_auc_clean), std(S.efficient_DA_auc_clean), length(S.efficient_DA_auc_clean), ...
    mean(S.non_eff_DA_auc_clean), std(S.non_eff_DA_auc_clean), length(S.non_eff_DA_auc_clean), ...
    test_name, p_DA_auc_clean, get_p_value_text(p_DA_auc_clean));

% Pre-entry normalized AUC
if ~isempty(S.eff_cck_auc_norm_clean)
    [p_CCK_pre_auc_clean, ~] = compare_groups(S.eff_cck_auc_norm_clean, S.non_cck_auc_norm_clean, S.cfg.stat_test_method_neural);
    [p_DA_pre_auc_clean, ~] = compare_groups(S.eff_da_auc_norm_clean, S.non_da_auc_norm_clean, S.cfg.stat_test_method_neural);
    fprintf('\n=== Pre-entry normalized AUC (0-1) ===\n');
    fprintf('CCK AUC(0-1): Efficient %.3f ± %.3f (n=%d) | Non-efficient %.3f ± %.3f (n=%d) -> %s p=%.4f %s\n', ...
        mean(S.eff_cck_auc_norm_clean), std(S.eff_cck_auc_norm_clean), numel(S.eff_cck_auc_norm_clean), ...
        mean(S.non_cck_auc_norm_clean), std(S.non_cck_auc_norm_clean), numel(S.non_cck_auc_norm_clean), ...
        test_name, p_CCK_pre_auc_clean, get_p_value_text(p_CCK_pre_auc_clean));
    fprintf('DA  AUC(0-1): Efficient %.3f ± %.3f (n=%d) | Non-efficient %.3f ± %.3f (n=%d) -> %s p=%.4f %s\n', ...
        mean(S.eff_da_auc_norm_clean), std(S.eff_da_auc_norm_clean), numel(S.eff_da_auc_norm_clean), ...
        mean(S.non_da_auc_norm_clean), std(S.non_da_auc_norm_clean), numel(S.non_da_auc_norm_clean), ...
        test_name, p_DA_pre_auc_clean, get_p_value_text(p_DA_pre_auc_clean));
end

% ==================== Save Raw AUC Data Points to Excel ====================
xlsx_file = sprintf('%s%s/NeuralActivity_raw_points_%dto%d.xlsx', cfg.loadpath, cfg.mode, cfg.trial_range(1), cfg.trial_range(end));

% Peri-entry CCK AUC raw points
if ~isempty(S.efficient_CCK_auc_clean) || ~isempty(S.non_eff_CCK_auc_clean)
    grp = [repmat({'Non-efficient'}, numel(S.non_eff_CCK_auc_clean), 1); repmat({'Efficient'}, numel(S.efficient_CCK_auc_clean), 1)];
    grp_idx = [ones(numel(S.non_eff_CCK_auc_clean),1); 2*ones(numel(S.efficient_CCK_auc_clean),1)];
    val = [S.non_eff_CCK_auc_clean(:); S.efficient_CCK_auc_clean(:)];
    T_cck = table(grp, grp_idx, val, 'VariableNames', {'Group','GroupIndex','Value'});
    writetable(T_cck, xlsx_file, 'Sheet', 'Peri_CCK_AUC');
end

% Peri-entry DA AUC raw points
if ~isempty(S.efficient_DA_auc_clean) || ~isempty(S.non_eff_DA_auc_clean)
    grp = [repmat({'Non-efficient'}, numel(S.non_eff_DA_auc_clean), 1); repmat({'Efficient'}, numel(S.efficient_DA_auc_clean), 1)];
    grp_idx = [ones(numel(S.non_eff_DA_auc_clean),1); 2*ones(numel(S.efficient_DA_auc_clean),1)];
    val = [S.non_eff_DA_auc_clean(:); S.efficient_DA_auc_clean(:)];
    T_da = table(grp, grp_idx, val, 'VariableNames', {'Group','GroupIndex','Value'});
    writetable(T_da, xlsx_file, 'Sheet', 'Peri_DA_AUC');
end

% Pre-entry normalized CCK AUC raw points
if ~isempty(S.eff_cck_auc_norm_clean)
    grp = [repmat({'Non-efficient'}, numel(S.non_cck_auc_norm_clean), 1); repmat({'Efficient'}, numel(S.eff_cck_auc_norm_clean), 1)];
    grp_idx = [ones(numel(S.non_cck_auc_norm_clean),1); 2*ones(numel(S.eff_cck_auc_norm_clean),1)];
    val = [S.non_cck_auc_norm_clean(:); S.eff_cck_auc_norm_clean(:)];
    T_cck_norm = table(grp, grp_idx, val, 'VariableNames', {'Group','GroupIndex','Value'});
    writetable(T_cck_norm, xlsx_file, 'Sheet', 'PreNorm_CCK_AUC');
end

% Pre-entry normalized DA AUC raw points
if ~isempty(S.eff_da_auc_norm_clean)
    grp = [repmat({'Non-efficient'}, numel(S.non_da_auc_norm_clean), 1); repmat({'Efficient'}, numel(S.eff_da_auc_norm_clean), 1)];
    grp_idx = [ones(numel(S.non_da_auc_norm_clean),1); 2*ones(numel(S.eff_da_auc_norm_clean),1)];
    val = [S.non_da_auc_norm_clean(:); S.eff_da_auc_norm_clean(:)];
    T_da_norm = table(grp, grp_idx, val, 'VariableNames', {'Group','GroupIndex','Value'});
    writetable(T_da_norm, xlsx_file, 'Sheet', 'PreNorm_DA_AUC');
end

fprintf('Raw AUC data points saved to: %s\n', xlsx_file);

% ==================== Figures (No Outliers) ====================
% Peri-entry figure
figure('Name', 'Peri-entry Neural Activity (No Outliers)', 'Position', [100 100 1600 400]);

subplot(1,4,1); ax1 = gca; hold(ax1,'on');
plot_mean_sem(ax1, S.time_vec, S.efficient_CCK_traces_clean, S.non_eff_CCK_traces_clean, S.colors_activity, 'Time from entry (s)', S.cfg.baseline_correction, 'vPAG CCK - Peri-entry Time Trace');
subplot(1,4,2); ax2 = gca; hold(ax2,'on');
plot_auc_box(ax2, S.efficient_CCK_auc_clean, S.non_eff_CCK_auc_clean, S.colors_activity, 'AUC', 'vPAG CCK AUC', p_CCK_auc_clean, '0-3s');
subplot(1,4,3); ax3 = gca; hold(ax3,'on');
plot_mean_sem(ax3, S.time_vec, S.efficient_DA_traces_clean, S.non_eff_DA_traces_clean, S.colors_activity, 'Time from entry (s)', S.cfg.baseline_correction, 'VTA DA - Peri-entry Time Trace');
subplot(1,4,4); ax4 = gca; hold(ax4,'on');
plot_auc_box(ax4, S.efficient_DA_auc_clean, S.non_eff_DA_auc_clean, S.colors_activity, 'AUC', 'VTA DA AUC', p_DA_auc_clean, '0-3s');

% Pre-entry normalized figure (if available)
if ~isempty(S.eff_cck_auc_norm_clean)
    figure('Name', 'Pre-entry Normalized Time (No Outliers)', 'Position', [100 100 1600 400]);
    subplot(1,4,1); axn1 = gca; hold(axn1,'on');
    plot_mean_sem(axn1, S.t_norm, S.efficient_CCK_pre_norm_clean, S.non_eff_CCK_pre_norm_clean, S.colors_activity, 'Normalized time', 0, 'vPAG CCK - Normalized Pre-entry');
    subplot(1,4,2); axn2 = gca; hold(axn2,'on');
    plot_auc_box(axn2, S.eff_cck_auc_norm_clean, S.non_cck_auc_norm_clean, S.colors_activity, 'AUC', 'vPAG CCK Pre-entry AUC', p_CCK_pre_auc_clean, '0-1');
    subplot(1,4,3); axn3 = gca; hold(axn3,'on');
    plot_mean_sem(axn3, S.t_norm, S.efficient_DA_pre_norm_clean, S.non_eff_DA_pre_norm_clean, S.colors_activity, 'Normalized time', 0, 'VTA DA - Normalized Pre-entry');
    subplot(1,4,4); axn4 = gca; hold(axn4,'on');
    plot_auc_box(axn4, S.eff_da_auc_norm_clean, S.non_da_auc_norm_clean, S.colors_activity, 'AUC', 'VTA DA Pre-entry AUC', p_DA_pre_auc_clean, '0-1');
end

% ==================== Local Functions ====================
function [data_clean, keep_idx] = remove_outliers(data)
    % Remove outliers using MATLAB's isoutlier function
    % Method: Median Absolute Deviation (MAD) - default for isoutlier
    % 
    % The MAD method identifies outliers as data points that deviate 
    % significantly from the median:
    %   - Compute MAD = median(|data - median(data)|)
    %   - Scaled MAD = c * MAD, where c ≈ 2.9658 (equivalent to ~3σ for normal data)
    %   - A point x is an outlier if |x - median(data)| > scaled MAD
    % 
    % This method is robust to non-normal distributions and less sensitive
    % to extreme values compared to z-score (mean/std-based) methods.
    % 
    % Input:
    %   data - vector of numeric values
    % Output:
    %   data_clean - data with outliers removed
    %   keep_idx - logical index (true = keep, false = outlier)
    
    keep_idx = ~isoutlier(data, 'median');
    data_clean = data(keep_idx);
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

function plot_mean_sem(ax, x, eff_traces, neff_traces, colors_activity, xlabel_text, isBaselineSub, title_text)
    % Interpolate to full time range for peri-entry traces
    if abs(x(1) - (-2)) < 0.1  % Peri-entry time trace
        x_target = linspace(-2, 3, 100);
        eff_traces_interp = zeros(size(eff_traces,1), length(x_target));
        neff_traces_interp = zeros(size(neff_traces,1), length(x_target));
        for i = 1:size(eff_traces,1)
            eff_traces_interp(i,:) = interp1(x, eff_traces(i,:), x_target, 'linear', 'extrap');
        end
        for i = 1:size(neff_traces,1)
            neff_traces_interp(i,:) = interp1(x, neff_traces(i,:), x_target, 'linear', 'extrap');
        end
        x = x_target;
        eff_traces = eff_traces_interp;
        neff_traces = neff_traces_interp;
    end
    
    eff_mean = nanmean(eff_traces, 1);
    eff_sem  = nanstd(eff_traces, 0, 1) / sqrt(size(eff_traces,1));
    neff_mean = nanmean(neff_traces, 1);
    neff_sem  = nanstd(neff_traces, 0, 1) / sqrt(size(neff_traces,1));
    
    if isBaselineSub
        xline(ax, 0, 'k--', 'LineWidth', 1, 'HandleVisibility', 'off');
    end

    % Use boundedline for plotting
    [l, p] = boundedline(x, eff_mean, eff_sem, x, neff_mean, neff_sem, 'transparency', 0.6, 'alpha');
    set(l(1), 'Color', colors_activity(1,:), 'LineWidth', 1, 'DisplayName', 'Efficient');
    set(l(2), 'Color', colors_activity(2,:), 'LineWidth', 1, 'DisplayName', 'Non-efficient');
    set(p(1), 'FaceColor', colors_activity(1,:), 'HandleVisibility', 'off');
    set(p(2), 'FaceColor', colors_activity(2,:), 'HandleVisibility', 'off');
    
    
    xlabel(ax, xlabel_text);
    ylabel(ax, 'Mean signal value');
    title(ax, sprintf('%s (n_eff=%d, n_neff=%d)', title_text, size(eff_traces,1), size(neff_traces,1)), 'Interpreter', 'none');
    legend(ax, 'Location', 'best', 'FontSize', 10, 'Box', 'off');
    
    % Set xlim: extend to 3s for peri-entry, use data range for normalized
    if abs(x(1) - (-2)) < 0.1  % Peri-entry time trace
        xlim(ax, [-2, 3]);
        set(ax, 'XTick', [-2 -1 0 1 2 3]);
    else  % Pre-entry normalized time
        xlim(ax, [x(1) x(end)]);
        set(ax, 'XTick', [0.2 0.6 1]);
    end
    
    % Set y-axis to have 5 ticks with 1 decimal place
    yl = ylim(ax);
    yticks_vals = linspace(yl(1), yl(2), 5);
    set(ax, 'YTick', yticks_vals);
    ytick_labels = arrayfun(@(x) format_tick_label(x), yticks_vals, 'UniformOutput', false);
    set(ax, 'YTickLabel', ytick_labels);
end

function plot_auc_box(ax, eff_auc, neff_auc, colors_activity, ylabel_text, title_text, pval, xlabel_text)
    % Swap order: neff on left (group 1), eff on right (group 2)
    data = [neff_auc; eff_auc];
    groups = [ones(length(neff_auc),1); 2*ones(length(eff_auc),1)];
    
    % Create boxplot with narrow width and no fill
    h = boxplot(ax, data, groups, 'Colors', 'k', 'Widths', 0.3, 'Symbol', '');
    set(h, 'LineWidth', 1.5);
    
    % Hide box outlines by making them invisible
    boxes = findobj(ax, 'Tag', 'Box');
    set(boxes, 'Visible', 'off');
    
    % Fill boxes with group colors (boxes(2) is neff/group1/left, boxes(1) is eff/group2/right)
    patch(get(boxes(2), 'XData'), get(boxes(2), 'YData'), colors_activity(2,:), ...
        'FaceAlpha', 0.6, 'EdgeColor', 'none');
    patch(get(boxes(1), 'XData'), get(boxes(1), 'YData'), colors_activity(1,:), ...
        'FaceAlpha', 0.6, 'EdgeColor', 'none');
    
    % Add jittered data points as black hollow circles
    j1 = 0.25 * (rand(length(neff_auc),1) - 0.5);
    j2 = 0.25 * (rand(length(eff_auc),1) - 0.5);
    scatter(ax, 1 + j1, neff_auc, 20, 'k', 'o', 'LineWidth', 0.25);
    scatter(ax, 2 + j2, eff_auc, 20, 'k', 'o', 'LineWidth', 0.25);
    
    % Add significance annotation
    y_max = max(data); y_min = min(data); yr = y_max - y_min + eps;
    plot(ax, [1 2], [y_max + 0.15*yr, y_max + 0.15*yr], 'k-', 'LineWidth', 0.5);
    text(ax, 1.5, y_max + 0.18*yr, get_p_value_text(pval), 'HorizontalAlignment', 'center');
    
    xlim([0.5,2.5])
    ylim(ax, [y_min - 0.1*yr, y_max + 0.25*yr]);
    set(ax, 'XTickLabel', {xlabel_text,xlabel_text});
    ylabel(ax, ylabel_text);
    title(ax, title_text);
    box(ax, 'off');  % Remove top and right axes
    
    % Set y-axis to have 5 ticks with 1 decimal place
    yl = ylim(ax);
    yticks_vals = linspace(yl(1), yl(2), 5);
    set(ax, 'YTick', yticks_vals);
    ytick_labels = arrayfun(@(x) format_tick_label(x), yticks_vals, 'UniformOutput', false);
    set(ax, 'YTickLabel', ytick_labels);
end

function label = format_tick_label(val)
    % Format tick label: show '0' instead of '-0.0' or '0.0'
    label = sprintf('%.1f', val);
    if strcmp(label, '-0.0') || strcmp(label, '0.0')
        label = '0';
    end
end
