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

sigma(sigma == 0) = 1;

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

%% 4. Select Random Test Images

rng('shuffle');

imagesPerClass = 5;

selectedIndices = [];

for c = 1:numel(classNames)

    classIndices = find( ...
        model.testIdx & ...
        labels == classNames{c});

    if numel(classIndices) < imagesPerClass
        error('Not enough test images in this class.');
    end

    randomOrder = randperm( ...
        numel(classIndices), imagesPerClass);

    selectedIndices = [selectedIndices; ...
        classIndices(randomOrder(:))];

end

numImages = numel(selectedIndices);

actualLabels = strings(numImages, 1);
predictedLabels = strings(numImages, 1);
voteScores = zeros(numImages, 1);
correctResults = false(numImages, 1);
imagePaths = strings(numImages, 1);

%% 5. Create Results Figure

fig = figure( ...
    'Name', 'Optimized Multiple Leaf Classification', ...
    'NumberTitle', 'off', ...
    'Color', 'white', ...
    'Position', [50 50 1500 900]);

t = tiledlayout(numel(classNames), ...
    imagesPerClass, ...
    'TileSpacing', 'compact', ...
    'Padding', 'compact');

fprintf('\n====================================\n');
fprintf('OPTIMIZED KNN - TESTING 15 IMAGES\n');
fprintf('====================================\n');

%% 6. Process and Classify Images

for i = 1:numImages

    imageIndex = selectedIndices(i);

    originalImg = readimage(imds, imageIndex);

    actualLabel = labels(imageIndex);

    %% Image Preprocessing

    if size(originalImg, 3) == 1

        originalImg = repmat( ...
            originalImg, [1 1 3]);

    end

    originalImg = imresize( ...
        originalImg, [256 256]);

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

        mask = bwareafilt(greenMask, 1);

    else

        mask = true(size(H));

    end

    mask = imopen(mask, strel('disk', 2));

    mask = imfill(mask, 'holes');

    if ~any(mask(:))

        mask = true(size(H));

    end

    %% Color Feature Extraction

    R = img(:,:,1);
    G = img(:,:,2);
    B = img(:,:,3);

    meanR = mean(R(mask));
    meanG = mean(G(mask));
    meanB = mean(B(mask));

    %% Texture Feature Extraction

    grayImg = rgb2gray(img);

    grayForGLCM = grayImg;

    grayForGLCM(~mask) = ...
        mean(grayImg(mask));

    glcm = graycomatrix(grayForGLCM, ...
        'Offset', [0 1], ...
        'NumLevels', 8, ...
        'GrayLimits', [0 1], ...
        'Symmetric', true);

    stats = graycoprops(glcm, ...
        {'Contrast', 'Energy', 'Homogeneity'});

    %% Shape Feature Extraction

    props = regionprops(mask, ...
        'Area', 'Perimeter');

    if ~isempty(props)

        areaValue = ...
            props(1).Area / numel(mask);

        perimeterValue = ...
            props(1).Perimeter / 256;

    else

        areaValue = 0;
        perimeterValue = 0;

    end

    %% Combine Features

    features = [ ...
        meanR, ...
        meanG, ...
        meanB, ...
        stats.Contrast, ...
        stats.Energy, ...
        stats.Homogeneity, ...
        areaValue, ...
        perimeterValue];

    %% Feature Normalization

    normalizedFeatures = ...
        (features - mu) ./ sigma;

    %% Optimized KNN Classification

    [predictedLabel, scores] = predict( ...
        knnModel, normalizedFeatures);

    predictedIndex = find( ...
        knnModel.ClassNames == predictedLabel, 1);

    voteScore = scores(predictedIndex) * 100;

    isCorrect = predictedLabel == actualLabel;

    %% Store Results

    actualLabels(i) = string(actualLabel);

    predictedLabels(i) = string(predictedLabel);

    voteScores(i) = voteScore;

    correctResults(i) = isCorrect;

    imagePaths(i) = erase( ...
        replace(string(imds.Files{imageIndex}), "\", "/"), ...
        datasetPrefix);

    %% Prepare Display Labels

    actualName = erase( ...
        string(actualLabel), 'Tomato_');

    actualName = replace(actualName, '_', ' ');

    predictedName = erase( ...
        string(predictedLabel), 'Tomato_');

    predictedName = replace( ...
        predictedName, '_', ' ');

    if isCorrect

        resultText = 'CORRECT';
        resultColor = [0 0.55 0];

    else

        resultText = 'INCORRECT';
        resultColor = [0.85 0 0];

    end

    %% Display Image

    nexttile;

    imshow(originalImg);

    title({ ...
        sprintf('Actual: %s', char(actualName)), ...
        sprintf('Predicted: %s', char(predictedName)), ...
        sprintf('%s | Vote: %.2f%%', ...
        resultText, voteScore)}, ...
        'Color', resultColor, ...
        'FontSize', 10, ...
        'FontWeight', 'bold', ...
        'Interpreter', 'none');

    %% Display Command Window Results

    fprintf(['Image %02d | Actual: %-22s | ' ...
        'Predicted: %-22s | %s\n'], ...
        i, ...
        char(actualLabel), ...
        char(predictedLabel), ...
        resultText);

end

%% 7. Calculate Sample Accuracy

correctCount = sum(correctResults);

incorrectCount = numImages - correctCount;

sampleAccuracy = ...
    (correctCount / numImages) * 100;

%% 8. Add Figure Title

title(t, sprintf( ...
    ['Optimized KNN (K = %d) - %d Test Images\n' ...
    'Sample Accuracy: %.2f%% | Full Test Accuracy: %.2f%%'], ...
    bestK, numImages, sampleAccuracy, model.accuracy), ...
    'FontSize', 17, ...
    'FontWeight', 'bold', ...
    'Color', 'black');

%% 9. Create Results Table

imageNumbers = (1:numImages)';

resultsTable = table( ...
    imageNumbers, ...
    imagePaths, ...
    actualLabels, ...
    predictedLabels, ...
    voteScores, ...
    correctResults, ...
    'VariableNames', { ...
    'Image_Number', ...
    'Image_Path', ...
    'Actual_Class', ...
    'Predicted_Class', ...
    'KNN_Vote_Percent', ...
    'Correct_Classification'});

%% 10. Display Final Results

fprintf('\n====================================\n');
fprintf('OPTIMIZED SAMPLE TEST RESULTS\n');
fprintf('====================================\n');

fprintf('Best K: %d\n', bestK);

fprintf('Total Test Images: %d\n', numImages);

fprintf('Correct Predictions: %d\n', ...
    correctCount);

fprintf('Incorrect Predictions: %d\n', ...
    incorrectCount);

fprintf('Sample Accuracy: %.2f%%\n', ...
    sampleAccuracy);

fprintf('Full Test Accuracy: %.2f%%\n', ...
    model.accuracy);

%% 11. Save Results

writetable(resultsTable, ...
    fullfile(resultsFolder, ...
    'Optimized_Multiple_Images_Results.csv'));

exportgraphics(fig, ...
    fullfile(resultsFolder, ...
    'Optimized_Multiple_Images_Classification.png'), ...
    'Resolution', 300);

%% 12. Completion Message

fprintf('\n====================================\n');
fprintf('MULTIPLE IMAGE TESTING COMPLETED!\n');
fprintf('All results saved in Results folder.\n');
fprintf('====================================\n');
