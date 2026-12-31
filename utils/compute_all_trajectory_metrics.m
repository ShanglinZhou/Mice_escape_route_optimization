function metrics_table = compute_all_trajectory_metrics(matPath, success_threshold_s, display_summary)
% compute_all_trajectory_metrics Load .mat file and compute metrics for all trajectories.
%
% Usage:
%   metrics_table = compute_all_trajectory_metrics('path/to/seed0_training_data.mat', 7);
%
% Inputs:
%   matPath                 : path to .mat file (from save_training_data)
%   success_threshold_s    : success threshold in seconds (default: 7)
%   display_summary         : boolean to display summary statistics (default: true)
%
% Outputs:
%   metrics_table           : table with columns:
%                             episode, success, escape_duration_sec, path_efficiency, total_distance_cm

if nargin < 1 || ~isfile(matPath)
    error('Provide a valid .mat file path.');
end
if nargin < 2
    success_threshold_s = 7; % 7 seconds default (matching compute_trajectory_metrics)
end
if nargin < 3
    display_summary = true;
end

S = load(matPath);

% Extract essential fields
if ~isfield(S, 'trajectories')
    error('Missing trajectories in %s', matPath);
end

trajectories = S.trajectories;
num_episodes = S.num_episodes;

% Environment parameters
env_grid_cm = S.env_grid_cm;
env_goal_center = S.env_goal_center(:)';
env_goal_radius_cells = S.env_goal_radius_cells;
env_obstacle_x_range = S.env_obstacle_x_range(:)';
env_dt_ms = S.env_dt_ms;
env_disk_center = S.env_disk_center;

% Pre-allocate arrays for metrics
episode_nums = zeros(num_episodes, 1);
success_list = zeros(num_episodes, 1);
escape_duration_list = zeros(num_episodes, 1);
path_efficiency_list = zeros(num_episodes, 1);
total_distance_cm_list = zeros(num_episodes, 1);
entry_idx_list = zeros(num_episodes, 1);

% Compute metrics for each trajectory
for i = 1:num_episodes
    traj = trajectories{i};
    
    if isempty(traj)
        episode_nums(i) = i;
        success_list(i) = NaN;
        escape_duration_list(i) = NaN;
        path_efficiency_list(i) = NaN;
        total_distance_cm_list(i) = NaN;
        entry_idx_list(i) = NaN;
        continue;
    end
    
    [success, escape_duration_s, path_efficiency, total_distance, entry_idx] = ...
        compute_trajectory_metrics(traj, env_goal_center, env_goal_radius_cells, ...
                                   env_obstacle_x_range, env_dt_ms, env_disk_center, success_threshold_s);
    
    episode_nums(i) = i;
    success_list(i) = success;
    escape_duration_list(i) = escape_duration_s;
    path_efficiency_list(i) = path_efficiency;
    total_distance_cm_list(i) = total_distance * env_grid_cm;
    entry_idx_list(i) = entry_idx;
end

% Create table
metrics_table = table(episode_nums, success_list, escape_duration_list, ...
                      path_efficiency_list, total_distance_cm_list, entry_idx_list, ...
                      'VariableNames', {'episode', 'success', 'escape_duration_sec', ...
                                        'path_efficiency', 'total_distance_cm', 'entry_idx'});

if display_summary
    % Print summary statistics
    fprintf('\n=== Trajectory Metrics Summary (%s) ===\n', matPath);
    fprintf('Total episodes: %d\n', num_episodes);
    fprintf('Success rate: %.1f%% (%d/%d)\n', ...
        sum(success_list) / num_episodes * 100, sum(success_list), num_episodes);
    fprintf('Escape duration (sec): mean=%.2f, std=%.2f, min=%.2f, max=%.2f\n', ...
        nanmean(escape_duration_list), nanstd(escape_duration_list), ...
        nanmin(escape_duration_list), nanmax(escape_duration_list) );
    fprintf('Path efficiency: mean=%.3f, std=%.3f, min=%.3f, max=%.3f\n', ...
        nanmean(path_efficiency_list), nanstd(path_efficiency_list), ...
        nanmin(path_efficiency_list), nanmax(path_efficiency_list));
    fprintf('Total distance (cm): mean=%.1f, std=%.1f, min=%.1f, max=%.1f\n', ...
        nanmean(total_distance_cm_list), nanstd(total_distance_cm_list), ...
        nanmin(total_distance_cm_list), nanmax(total_distance_cm_list));
end

end
