
clc;
clear;
close all;
%% 1. Project Paths

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);

maskFolder = fullfile(projectFolder, ...
    'Ground_Truth_Masks');

resultsFolder = fullfile(projectFolder, ...
    'Results');

if ~isfolder(maskFolder)
    error('Ground_Truth_Masks folder not found.');
end

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

%% 2. Load Selected Images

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
numImages = numel(selectedFiles);

IoUValues = zeros(numImages, 1);
intersectionPixels = zeros(numImages, 1);
unionPixels = zeros(numImages, 1);
%% 3. Verify Ground Truth Mask

for i = 1:numImages

    maskPath = fullfile(maskFolder, ...
        sprintf('Mask_%02d.png', i));

    if ~isfile(maskPath)
        error('Missing Ground Truth Mask: %02d', i);
    end

end

fprintf('All %d Ground Truth Masks found.\n', ...
    numImages);

fprintf('\n====================================\n');
fprintf('SEGMENTATION PERFORMANCE EVALUATION\n');
fprintf('====================================\n');

%% 4. Evaluate All Images

for i = 1:numImages

    %% Read original image

    originalImg = imread(selectedFiles{i});
    originalImg = imresize(originalImg, [256 256]);

    if size(originalImg, 3) == 1
        originalImg = repmat(originalImg, [1 1 3]);
    end

    %% Load Ground Truth Mask

    maskPath = fullfile(maskFolder, ...
        sprintf('Mask_%02d.png', i));

    groundTruthMask = logical(imread(maskPath));

    if ~isequal(size(groundTruthMask), [256 256])
        error('Invalid mask size for image %02d.', i);
    end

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

    %% Morphological Processing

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

    %% Calculate Intersection and Union

    intersection = groundTruthMask & predictedMask;

    unionMask = groundTruthMask | predictedMask;

    intersectionPixels(i) = nnz(intersection);
    unionPixels(i) = nnz(unionMask);

    %% Calculate IoU

    if unionPixels(i) > 0

        IoUValues(i) = ...
            intersectionPixels(i) / unionPixels(i);

    else

        IoUValues(i) = NaN;

    end

    fprintf('Image %02d | %-22s | IoU: %.2f%%\n', ...
        i, char(selectedLabels(i)), ...
        IoUValues(i) * 100);

end

%% 5. Calculate Overall Mean IoU

meanIoU = mean(IoUValues, 'omitnan');

minIoU = min(IoUValues, [], 'omitnan');

maxIoU = max(IoUValues, [], 'omitnan');

%% 6. Calculate Mean IoU for Each Class

classNames = categories(selectedLabels);

numClasses = numel(classNames);

classMeanIoU = zeros(numClasses, 1);

classImageCount = zeros(numClasses, 1);

for c = 1:numClasses

    classIndices = ...
        selectedLabels == classNames{c};

    classMeanIoU(c) = mean( ...
        IoUValues(classIndices), 'omitnan');

    classImageCount(c) = sum(classIndices);

end

%% 7. Create Results Tables

imageNumbers = (1:numImages)';

IoUTable = table( ...
    imageNumbers, ...
    selectedLabels(:), ...
    intersectionPixels, ...
    unionPixels, ...
    IoUValues, ...
    IoUValues * 100, ...
    'VariableNames', { ...
    'Image_Number', ...
    'Class', ...
    'Intersection_Pixels', ...
    'Union_Pixels', ...
    'IoU', ...
    'IoU_Percent'});

classTable = table( ...
    string(classNames(:)), ...
    classImageCount, ...
    classMeanIoU * 100, ...
    'VariableNames', { ...
    'Class', ...
    'Number_of_Images', ...
    'Mean_IoU_Percent'});

%% 8. Display Final Results

fprintf('\n====================================\n');
fprintf('FINAL SEGMENTATION RESULTS\n');
fprintf('====================================\n');

fprintf('Evaluated Images: %d\n', numImages);

fprintf('Mean IoU: %.2f%%\n', meanIoU * 100);

fprintf('Minimum IoU: %.2f%%\n', minIoU * 100);

fprintf('Maximum IoU: %.2f%%\n', maxIoU * 100);

fprintf('\nIoU Results for All Images:\n');

disp(IoUTable);

fprintf('\nMean IoU for Each Class:\n');

disp(classTable);

%% 9. Save Results

writetable(IoUTable, fullfile(resultsFolder, ...
    'IoU_Results_All_Images.csv'));

writetable(classTable, fullfile(resultsFolder, ...
    'IoU_Class_Results.csv'));

save(fullfile(resultsFolder, ...
    'Mean_IoU_Results.mat'), ...
    'IoUValues', ...
    'meanIoU', ...
    'minIoU', ...
    'maxIoU', ...
    'classMeanIoU', ...
    'IoUTable', ...
    'classTable');

%% 10. Plot IoU for All Images

fig1 = figure( ...
    'Name', 'IoU for All Test Images', ...
    'Color', 'white', ...
    'Position', [100 100 1100 500]);

bar(imageNumbers, IoUValues * 100, ...
    'FaceColor', [0.20 0.55 0.75]);

hold on;

yline(meanIoU * 100, '--r', ...
    sprintf('Mean IoU = %.2f%%', meanIoU * 100), ...
    'LineWidth', 2);

xlabel('Image Number');
ylabel('IoU (%)');

title('Segmentation IoU for 15 Test Images');

xticks(1:numImages);
ylim([0 110]);

grid on;

set(gca, ...
    'Color', 'white', ...
    'XColor', 'black', ...
    'YColor', 'black', ...
    'FontSize', 11);

for i = 1:numImages

    text(i, IoUValues(i) * 100 + 2, ...
        sprintf('%.1f', IoUValues(i) * 100), ...
        'HorizontalAlignment', 'center', ...
        'Color', 'black', ...
        'FontSize', 9);

end

hold off;

exportgraphics(fig1, ...
    fullfile(resultsFolder, ...
    'IoU_All_Images.png'), ...
    'Resolution', 300);

%% 11. Plot Mean IoU by Class

fig2 = figure( ...
    'Name', 'Mean IoU by Class', ...
    'Color', 'white', ...
    'Position', [150 150 850 500]);

b = bar(classMeanIoU * 100);

b.FaceColor = 'flat';

colors = [
    0.20 0.55 0.75
    0.90 0.50 0.20
    0.30 0.70 0.40
];

b.CData = colors(1:numClasses, :);

xticks(1:numClasses);

displayNames = erase(string(classNames), 'Tomato_');
displayNames = replace(displayNames, '_', ' ');

xticklabels(displayNames);

ylabel('Mean IoU (%)');

title('Mean Segmentation IoU by Class');

ylim([0 110]);

grid on;

set(gca, ...
    'Color', 'white', ...
    'XColor', 'black', ...
    'YColor', 'black', ...
    'FontSize', 12);

for c = 1:numClasses

    text(c, classMeanIoU(c) * 100 + 2, ...
        sprintf('%.2f%%', classMeanIoU(c) * 100), ...
        'HorizontalAlignment', 'center', ...
        'FontWeight', 'bold', ...
        'Color', 'black');

end

exportgraphics(fig2, ...
    fullfile(resultsFolder, ...
    'IoU_Class_Comparison.png'), ...
    'Resolution', 300);

%% 12. Completion Message

fprintf('\n====================================\n');
fprintf('IOU EVALUATION COMPLETED SUCCESSFULLY!\n');
fprintf('All results saved in Results folder.\n');
fprintf('====================================\n');
