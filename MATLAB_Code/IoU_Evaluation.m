
clc;
clear;
close all;

%% Load selected images

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);

maskFolder = fullfile(projectFolder, ...
    'Ground_Truth_Masks');

selectedImagesPath = fullfile(maskFolder, ...
    'Selected_IoU_Images.mat');

if ~isfile(selectedImagesPath)
    error('Selected_IoU_Images.mat not found.');
end

load(selectedImagesPath);

for i = 1:numel(selectedFiles)

    selectedFiles{i} = fullfile(projectFolder, ...
        selectedFiles{i});

    if ~isfile(selectedFiles{i})
        error('Selected IoU image %02d not found.', i);
    end

end
%% Select first image

imageNumber = 1;

originalImg = imread(selectedFiles{imageNumber});
originalImg = imresize(originalImg, [256 256]);

%% Load Ground Truth Mask

groundTruthMask = imread(fullfile(maskFolder, ...
    sprintf('Mask_%02d.png', imageNumber)));

groundTruthMask = logical(groundTruthMask);

%% Image Preprocessing

img = im2double(originalImg);

for c = 1:3
    img(:,:,c) = medfilt2( ...
        img(:,:,c), [3 3], 'symmetric');
end

%% HSV Segmentation

hsvImg = rgb2hsv(img);

H = hsvImg(:,:,1);
S = hsvImg(:,:,2);
V = hsvImg(:,:,3);

greenMask = ...
    (H >= 0.16) & ...
    (H <= 0.48) & ...
    (S > 0.18) & ...
    (V > 0.08);

greenMask = bwareaopen(greenMask, 100);

greenMask = imclose(greenMask, ...
    strel('disk', 9));

greenMask = imfill(greenMask, 'holes');

if any(greenMask(:))
    predictedMask = bwareafilt(greenMask, 1);
else
    predictedMask = true(size(H));
end

predictedMask = imopen(predictedMask, ...
    strel('disk', 2));

predictedMask = imfill(predictedMask, 'holes');

if ~any(predictedMask(:))
    predictedMask = true(size(H));
end

%% Calculate IoU

intersection = groundTruthMask & predictedMask;
unionMask = groundTruthMask | predictedMask;

IoU = nnz(intersection) / nnz(unionMask);

fprintf('\n============================\n');
fprintf('IoU EVALUATION - IMAGE %02d\n', imageNumber);
fprintf('============================\n');

fprintf('Class: %s\n', ...
    char(selectedLabels(imageNumber)));

fprintf('Intersection Pixels: %d\n', ...
    nnz(intersection));

fprintf('Union Pixels: %d\n', ...
    nnz(unionMask));

fprintf('IoU: %.4f\n', IoU);
fprintf('IoU Percentage: %.2f%%\n', IoU * 100);

%% Visualize Results

figure('Name', 'IoU Evaluation', ...
    'Color', 'white', ...
    'Position', [100 100 1200 450]);

subplot(1,4,1);
imshow(originalImg);
title('Original Image', 'Color', 'black');

subplot(1,4,2);
imshow(groundTruthMask);
title('Ground Truth Mask', 'Color', 'black');

subplot(1,4,3);
imshow(predictedMask);
title('Predicted Mask', 'Color', 'black');

subplot(1,4,4);
imshow(labeloverlay(originalImg, ...
    uint8(intersection), ...
    'Colormap', [0 1 0], ...
    'Transparency', 0.5));

title(sprintf('IoU = %.2f%%', IoU * 100), ...
    'Color', 'black');

sgtitle('Segmentation Performance Evaluation', ...
    'Color', 'black');
