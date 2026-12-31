% init_project.m
% call this function first when using Matlab code from this project
% it sets up the paths and working directory
function init_project()
    project_root = fileparts(mfilename('fullpath'));

    addpath(genpath(fullfile(project_root, 'utils')));

    % Vendored third-party plotting helpers used by MakeFigures (panel gh).
    boundedline_root = fullfile(project_root, 'utils', 'boundedline-pkg');
    addpath(fullfile(boundedline_root, 'boundedline'));
    addpath(fullfile(boundedline_root, 'Inpaint_nans'));
    addpath(fullfile(boundedline_root, 'catuneven'));
    addpath(fullfile(boundedline_root, 'singlepatch'));

    cd(project_root);
    
    fprintf('Project initialized successfully!\n');
    fprintf('Current Path: %s\n', pwd);
end