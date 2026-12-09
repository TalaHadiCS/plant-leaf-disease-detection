clc;
clear;
close all;

%% 1. Project Paths

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);

maskFolder = fullfile(projectFolder, ...
    'Ground_Truth_Masks');

%% 2. Load Selected Images

selectedImagesPath = fullfile(maskFolder, ...
    'Selected_IoU_Images.mat');

if ~isfile(selectedImagesPath)
    error('Selected_IoU_Images.mat not found.');
end

load(selectedImagesPath);

numImages = numel(selectedFiles);

%% 3. Verify Selected Images

for i = 1:numImages

    selectedFiles{i} = fullfile(projectFolder, ...
        selectedFiles{i});

    if ~isfile(selectedFiles{i})
        error('Selected image %02d not found.', i);
    end

end

%% 4. Display Selected Images

figure('Name', 'IoU Evaluation Images');

tiledlayout(3,5, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

for i = 1:numImages

    img = imread(selectedFiles{i});

    nexttile;
    imshow(img);

    title(sprintf('Image %02d\n%s', ...
        i, char(selectedLabels(i))), ...
        'Interpreter', 'none');

end

sgtitle('Selected Images for IoU Evaluation');

fprintf('\n%d original test images loaded successfully!\n', ...
    numImages);