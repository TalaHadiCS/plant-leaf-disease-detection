clc;
clear;
close all;

%% 1. Project Paths

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);

datasetFolder = fullfile(projectFolder, ...
    'Classification_Dataset');

resultsFolder = fullfile(projectFolder, 'Results');

modelsFolder = fullfile(projectFolder, 'Models');

if ~isfolder(datasetFolder)
    error('Classification_Dataset folder not found.');
end

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

%% 2. Load Optimized KNN Model

model = load(fullfile(modelsFolder, ...
    'Optimized_KNN_Model.mat'));

knnModel = model.knnModel;
mu = model.mu;
sigma = model.sigma;
bestK = model.bestK;

%% 3. Load Dataset

imds = imageDatastore(datasetFolder, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

% Convert paths to portable dataset-relative paths

currentFiles = replace(string(imds.Files), "\", "/");

savedFiles = replace(string(model.datasetFiles), "\", "/");

datasetPrefix = replace(string(datasetFolder), "\", "/") + "/";

currentFiles = erase(currentFiles, datasetPrefix);

for i = 1:numel(savedFiles)

    if contains(savedFiles(i), "Classification_Dataset/")
        savedFiles(i) = extractAfter(savedFiles(i), ...
            "Classification_Dataset/");
    end

end

currentFiles = currentFiles(:);
savedFiles = savedFiles(:);

[found, fileOrder] = ismember(savedFiles, currentFiles);

if ~all(found) || ...
        numel(savedFiles) ~= numel(currentFiles) || ...
        numel(unique(fileOrder)) ~= numel(currentFiles)

    error('Dataset files do not match the saved model.');

end

imds = subset(imds, fileOrder);

labels = imds.Labels;
classNames = categories(labels);

%% 4. Select Random Test Image

% 1 = Early Blight
% 2 = Late Blight
% 3 = Healthy

selectedClass = 3;

rng('shuffle');

classIndices = find( ...
    model.testIdx & ...
    labels == classNames{selectedClass});

randomIndex = classIndices( ...
    randi(numel(classIndices)));

originalImg = readimage(imds, randomIndex);

actualLabel = labels(randomIndex);

%% 5. Image Preprocessing

if size(originalImg,3) == 1
    originalImg = repmat(originalImg, [1 1 3]);
end

originalImg = imresize(originalImg, [256 256]);

img = im2double(originalImg);

for c = 1:3

    img(:,:,c) = medfilt2( ...
        img(:,:,c), [3 3], 'symmetric');

end

%% 6. HSV Segmentation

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

    mask = bwareafilt(greenMask, 1);

else

    mask = true(size(H));

end

mask = imopen(mask, strel('disk', 2));

mask = imfill(mask, 'holes');

if ~any(mask(:))
    mask = true(size(H));
end

%% 7. Create Segmented Image

segmentedImg = img;

for c = 1:3

    channel = segmentedImg(:,:,c);
    channel(~mask) = 0;
    segmentedImg(:,:,c) = channel;

end

%% 8. Color Feature Extraction

R = img(:,:,1);
G = img(:,:,2);
B = img(:,:,3);

meanR = mean(R(mask));
meanG = mean(G(mask));
meanB = mean(B(mask));

%% 9. Texture Feature Extraction

grayImg = rgb2gray(img);

grayForGLCM = grayImg;

grayForGLCM(~mask) = mean(grayImg(mask));

glcm = graycomatrix(grayForGLCM, ...
    'Offset', [0 1], ...
    'NumLevels', 8, ...
    'GrayLimits', [0 1], ...
    'Symmetric', true);

stats = graycoprops(glcm, ...
    {'Contrast','Energy','Homogeneity'});

%% 10. Shape Feature Extraction

props = regionprops(mask, ...
    'Area', 'Perimeter');

if ~isempty(props)

    areaValue = props(1).Area / numel(mask);

    perimeterValue = props(1).Perimeter / 256;

else

    areaValue = 0;
    perimeterValue = 0;

end

%% 11. Combine and Normalize Features

features = [ ...
    meanR, ...
    meanG, ...
    meanB, ...
    stats.Contrast, ...
    stats.Energy, ...
    stats.Homogeneity, ...
    areaValue, ...
    perimeterValue];

sigma(sigma == 0) = 1;

normalizedFeatures = ...
    (features - mu) ./ sigma;

%% 12. Optimized KNN Classification

[predictedLabel, scores] = predict( ...
    knnModel, normalizedFeatures);

predictedIndex = find( ...
    knnModel.ClassNames == predictedLabel, 1);

voteScore = scores(predictedIndex) * 100;

isCorrect = predictedLabel == actualLabel;

actualName = erase(string(actualLabel), 'Tomato_');
actualName = replace(actualName, '_', ' ');

predictedName = erase( ...
    string(predictedLabel), 'Tomato_');

predictedName = replace(predictedName, '_', ' ');

if isCorrect

    resultText = 'CORRECT CLASSIFICATION';
    resultColor = [0 0.55 0];

else

    resultText = 'INCORRECT CLASSIFICATION';
    resultColor = [0.85 0 0];

end

%% 13. Create Final Visualization

fig = figure( ...
    'Name', 'Optimized Plant Disease Detection', ...
    'NumberTitle', 'off', ...
    'Color', 'white', ...
    'Position', [50 50 1300 800]);

tiledlayout(2,3, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

%% Original Image

nexttile;
imshow(originalImg);

title('1. Original Image', ...
    'Color', 'black');

%% Preprocessed Image

nexttile;
imshow(img);

title('2. Preprocessed Image', ...
    'Color', 'black');

%% Binary Mask

nexttile;
imshow(mask);

title('3. HSV Segmentation Mask', ...
    'Color', 'black');

%% Segmented Leaf

nexttile;
imshow(segmentedImg);

title('4. Segmented Leaf', ...
    'Color', 'black');

%% Leaf Boundary

nexttile;
imshow(originalImg);

hold on;

visboundaries(mask, ...
    'Color', 'g', ...
    'LineWidth', 1);

hold off;

title('5. Detected Leaf Boundary', ...
    'Color', 'black');

%% Classification Results

nexttile;

axis off;

text(0.5, 0.90, ...
    '6. Classification Results', ...
    'HorizontalAlignment', 'center', ...
    'FontSize', 14, ...
    'FontWeight', 'bold', ...
    'Color', 'black');

text(0.5, 0.73, ...
    sprintf('Actual: %s', char(actualName)), ...
    'HorizontalAlignment', 'center', ...
    'FontSize', 13, ...
    'Color', 'black');

text(0.5, 0.59, ...
    sprintf('Predicted: %s', char(predictedName)), ...
    'HorizontalAlignment', 'center', ...
    'FontSize', 13, ...
    'FontWeight', 'bold', ...
    'Color', resultColor);

text(0.5, 0.45, ...
    resultText, ...
    'HorizontalAlignment', 'center', ...
    'FontSize', 12, ...
    'FontWeight', 'bold', ...
    'Color', resultColor);

text(0.5, 0.31, ...
    sprintf('KNN Vote Score: %.2f%%', voteScore), ...
    'HorizontalAlignment', 'center', ...
    'FontSize', 12, ...
    'Color', 'black');

text(0.5, 0.18, ...
    sprintf('Best K: %d', bestK), ...
    'HorizontalAlignment', 'center', ...
    'FontSize', 12, ...
    'Color', 'black');

text(0.5, 0.05, ...
    sprintf('Full Test Accuracy: %.2f%%', ...
    model.accuracy), ...
    'HorizontalAlignment', 'center', ...
    'FontSize', 12, ...
    'Color', 'black');

sgtitle( ...
    'Plant Leaf Disease Detection - Optimized KNN', ...
    'FontSize', 18, ...
    'FontWeight', 'bold', ...
    'Color', 'black');

%% 14. Display Results in Command Window

fprintf('\n====================================\n');
fprintf('FINAL DISEASE DETECTION RESULTS\n');
fprintf('====================================\n');

fprintf('Actual Class: %s\n', ...
    char(actualLabel));

fprintf('Predicted Class: %s\n', ...
    char(predictedLabel));

fprintf('Result: %s\n', resultText);

fprintf('KNN Vote Score: %.2f%%\n', voteScore);

fprintf('Best K: %d\n', bestK);

fprintf('Full Test Accuracy: %.2f%%\n', ...
    model.accuracy);

%% 15. Save Final Visualization

outputPath = fullfile(resultsFolder, ...
    sprintf('Final_Optimized_Class_%d.png', ...
    selectedClass));

exportgraphics(fig, outputPath, ...
    'Resolution', 300);

fprintf('\nVisualization saved successfully!\n');
fprintf('====================================\n');
