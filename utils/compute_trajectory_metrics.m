function [success, escape_duration_s, path_efficiency, total_distance, entry_idx] = ...
    compute_trajectory_metrics(trajectory, env_goal_center, env_goal_radius_cells, ...
                               env_obstacle_x_range, env_dt_ms, env_disk_center, success_threshold_s)
% compute_trajectory_metrics Calculate behavioral metrics from a single trajectory.
%
% Usage:
%   [success, escape_duration_s, path_efficiency, total_distance, entry_idx] = ...
%       compute_trajectory_metrics(trajectory, env_goal_center, env_goal_radius_cells, ...
%                                  env_obstacle_x_range, env_dt_ms, success_threshold_s)
%
% Inputs:
%   trajectory              : N x 2 matrix of positions [x, y]
%   env_goal_center         : 1 x 2 vector [gx, gy]
%   env_goal_radius_cells   : scalar radius in cells
%   env_obstacle_x_range    : 1 x 2 vector [x_min, x_max] for obstacle band
%   env_dt_ms               : time step in milliseconds
%   env_disk_center         : 1 x 2 vector [x, y] center of the disk obstacle
%   success_threshold_s     : success threshold time in seconds (default: 7)
%
% Outputs:
%   success                 : 1 if escape_duration < success_threshold, 0 otherwise
%   escape_duration_s       : time from start to goal entry in seconds
%   path_efficiency         : (d1+d2)/(r1+r2) where d=straight-line, r=path distance
%   total_distance          : Euclidean distance traveled along trajectory (in cells)
%   entry_idx               : index of first entry into goal region (or NaN if never entered)

if nargin < 6
    success_threshold_s = 7; % 7 seconds 
end

% Ensure trajectory is N x 2
if size(trajectory, 2) ~= 2
    error('Trajectory must be N x 2 matrix.');
end

N = size(trajectory, 1);
if N < 2
    success = 0;
    escape_duration_s = NaN;
    path_efficiency = NaN;
    total_distance = NaN;
    entry_idx = NaN;
    return;
end

% Find first entry into goal region
trajectory = double(trajectory);
distances_to_goal = vecnorm(trajectory - env_goal_center, 2, 2);
entry_mask = distances_to_goal <= env_goal_radius_cells;
entry_indices = find(entry_mask);

if isempty(entry_indices)
    % Never entered goal region
    success = 0;
    escape_duration_s = NaN;
    path_efficiency = NaN;
    total_distance = NaN;
    entry_idx = NaN;
    return;
end

entry_idx = entry_indices(1);
escape_duration_ms = (entry_idx - 1) * env_dt_ms; % in milliseconds
escape_duration_s = escape_duration_ms / 1000; % convert to seconds

% Truncate trajectory to goal entry point
traj_truncated = trajectory(1:entry_idx, :);

% 1. SUCCESS: based on escape duration (compare seconds to seconds threshold)
success = escape_duration_s < success_threshold_s;

% 2. TOTAL DISTANCE (in cells): sum of step distances
step_distances = vecnorm(diff(traj_truncated), 2, 2);
total_distance = sum(step_distances);

% 3. PATH EFFICIENCY: find closest point to obstacle endpoint, split trajectory
%    Obstacle endpoints are at [x_min, y_obs] and [x_max, y_obs]
obstacle_x_min = env_obstacle_x_range(1);
obstacle_x_max = env_obstacle_x_range(2);
obstacle_y = env_disk_center(2);

% Distance from each point to nearest obstacle endpoint
endpoint1 = [obstacle_x_min, obstacle_y];
endpoint2 = [obstacle_x_max, obstacle_y];
dist_to_ep1 = vecnorm(traj_truncated - endpoint1, 2, 2);
dist_to_ep2 = vecnorm(traj_truncated - endpoint2, 2, 2);
dist_to_obstacle = min(dist_to_ep1, dist_to_ep2);

% Find closest point to obstacle
[~, t_min_idx] = min(dist_to_obstacle);

% Segment 1: t0 (index 1) to t_min (index t_min_idx)
traj_seg1 = traj_truncated(1:t_min_idx, :);
r1 = sum(vecnorm(diff(traj_seg1), 2, 2));
d1 = norm(traj_seg1(end,:) - traj_seg1(1,:));

% Segment 2: t_min (index t_min_idx) to goal entry (index entry_idx)
traj_seg2 = traj_truncated(t_min_idx:end, :);
r2 = sum(vecnorm(diff(traj_seg2), 2, 2));
d2 = norm(traj_seg2(end,:) - traj_seg2(1,:));

% Path efficiency
if (r1 + r2) > 1e-6
    path_efficiency = (d1 + d2) / (r1 + r2);
else
    path_efficiency = NaN;
end

end
