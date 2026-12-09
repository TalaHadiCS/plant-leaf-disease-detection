
clc;
clear;
close all;

%% 1. Project Paths

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);

maskFolder = fullfile(projectFolder, ...
    'Ground_Truth_Masks');

if ~isfolder(maskFolder)
    mkdir(maskFolder);
end

%% 2. Load Selected Images

selectedImagesPath = fullfile(maskFolder, ...
    'Selected_IoU_Images.mat');

if ~isfile(selectedImagesPath)
    error('Run Select_IoU_Images.m first.');
end

load(selectedImagesPath);

for i = 1:numel(selectedFiles)

    selectedFiles{i} = fullfile(projectFolder, ...
        selectedFiles{i});

    if ~isfile(selectedFiles{i})
        error('Selected IoU image %02d not found.', i);
    end

end
numImages = numel(selectedFiles);

%% 3. Create Ground Truth Masks

for i = 1:numImages

    maskPath = fullfile(maskFolder, ...
        sprintf('Mask_%02d.png', i));

    % Skip previously saved masks
    if isfile(maskPath)

        fprintf('Image %02d: Mask already saved.\n', i);
        continue;

    end

    %% Read and resize image

    img = imread(selectedFiles{i});
    img = imresize(img, [256 256]);

    %% Display image

    fig = figure( ...
        'Name', sprintf('Ground Truth - Image %02d', i), ...
        'NumberTitle', 'off', ...
        'Color', 'white', ...
        'Position', [100 100 850 800]);

    ax = axes('Parent', fig);

    imshow(img, 'Parent', ax);

    title(ax, sprintf( ...
        'Image %02d / %02d - %s', ...
        i, numImages, char(selectedLabels(i))), ...
        'Interpreter', 'none', ...
        'Color', 'black');

    fprintf('\nImage %02d / %02d\n', i, numImages);
    fprintf('Draw the complete leaf boundary.\n');
    fprintf('Double-click to finish drawing.\n');

    %% Draw polygon manually

    roi = drawpolygon(ax, ...
        'Color', 'yellow', ...
        'LineWidth', 1.5);

    if ~isvalid(roi) || isempty(roi.Position)
        fprintf('Drawing cancelled. Run again to resume.\n');
        return;
    end

    %% Generate binary mask

    groundTruthMask = createMask(roi);

    %% Preview the mask

    previewFig = figure( ...
        'Name', 'Mask Preview', ...
        'NumberTitle', 'off', ...
        'Color', 'white');

    subplot(1,2,1);
    imshow(img);
    title('Original Image', 'Color', 'black');

    subplot(1,2,2);
    imshow(groundTruthMask);
    title('Ground Truth Mask', 'Color', 'black');

    %% Confirm mask

    choice = questdlg( ...
        'Save this Ground Truth Mask?', ...
        'Confirm Mask', ...
        'Save', 'Redraw', 'Stop', 'Save');

    if strcmp(choice, 'Save')

        imwrite(groundTruthMask, maskPath);

        fprintf('Mask_%02d.png saved successfully!\n', i);

        close(previewFig);
        close(fig);

    elseif strcmp(choice, 'Redraw')

        close(previewFig);
        close(fig);

        fprintf('Mask not saved. Run again to redraw.\n');
        return;

    else

        close(previewFig);
        close(fig);

        fprintf('Progress saved. Run again to continue.\n');
        return;

    end

end

%% 4. Verify Saved Masks

savedCount = 0;

for i = 1:numImages

    maskPath = fullfile(maskFolder, ...
        sprintf('Mask_%02d.png', i));

    if isfile(maskPath)
        savedCount = savedCount + 1;
    end

end

fprintf('\n====================================\n');
fprintf('GROUND TRUTH MASK CREATION COMPLETED\n');
fprintf('====================================\n');
fprintf('Saved Masks: %d / %d\n', ...
    savedCount, numImages);
fprintf('All masks saved successfully!\n');
fprintf('====================================\n');
