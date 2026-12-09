
clc;
clear;
close all;

%% =========================================================
% PLANT LEAF DISEASE DETECTION
% Improved Image Segmentation + Feature Extraction + KNN
% ==========================================================

%% 1. Project Paths

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);

datasetFolder = fullfile(projectFolder, ...
    'Classification_Dataset');

resultsFolder = fullfile(projectFolder, 'Results');

modelsFolder = fullfile(projectFolder, 'Models');

if ~isfolder(datasetFolder)
    error('Classification_Dataset folder was not found.');
end

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

if ~isfolder(modelsFolder)
    mkdir(modelsFolder);
end

%% 2. Load Dataset

imds = imageDatastore(datasetFolder, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

numImages = numel(imds.Files);
labels = imds.Labels;

fprintf('\n========================================\n');
fprintf('PLANT LEAF DISEASE DETECTION PROJECT\n');
fprintf('========================================\n');

fprintf('Total Images: %d\n', numImages);

disp(countEachLabel(imds));

%% 3. Initialize Feature Matrix

% Eight features:
% 1. Mean Red
% 2. Mean Green
% 3. Mean Blue
% 4. GLCM Contrast
% 5. GLCM Energy
% 6. GLCM Homogeneity
% 7. Area Ratio
% 8. Perimeter Ratio

numFeatures = 8;

features = zeros(numImages, numFeatures);

featureNames = { ...
    'Mean_R', ...
    'Mean_G', ...
    'Mean_B', ...
    'Contrast', ...
    'Energy', ...
    'Homogeneity', ...
    'Area_Ratio', ...
    'Perimeter_Ratio'};

fprintf('\nStarting improved image segmentation...\n');

%% 4. Process All Images

for i = 1:numImages

    %% Read Image

    img = readimage(imds, i);

    if size(img, 3) == 1
        img = repmat(img, [1 1 3]);
    end

    img = im2double(imresize(img, [256 256]));

    %% 4.1 Improved Image Segmentation

    hsvImg = rgb2hsv(img);

    H = hsvImg(:,:,1);
    S = hsvImg(:,:,2);
    V = hsvImg(:,:,3);

    % Detect green leaf regions
    greenMask = (H >= 0.16) & (H <= 0.48) & ...
                (S > 0.18) & (V > 0.08);

    % Remove small unwanted regions
    greenMask = bwareaopen(greenMask, 100);

    % Connect nearby leaf regions
    greenMask = imclose(greenMask, strel('disk', 9));

    % Fill holes inside leaf
    greenMask = imfill(greenMask, 'holes');

    % Keep largest connected component
    if any(greenMask(:))
        mask = bwareafilt(greenMask, 1);
    else
        % Fallback if segmentation fails
        mask = true(size(H));
    end

    % Smooth boundaries
    mask = imopen(mask, strel('disk', 2));
    mask = imfill(mask, 'holes');

    % Ensure mask is not empty
    if ~any(mask(:))
        mask = true(size(H));
    end

    %% 4.2 Color Feature Extraction

    R = img(:,:,1);
    G = img(:,:,2);
    B = img(:,:,3);

    meanR = mean(R(mask));
    meanG = mean(G(mask));
    meanB = mean(B(mask));

    %% 4.3 Texture Feature Extraction

    grayImg = rgb2gray(img);

    grayForGLCM = grayImg;

    grayForGLCM(~mask) = mean(grayImg(mask));

    glcm = graycomatrix(grayForGLCM, ...
        'Offset', [0 1], ...
        'NumLevels', 8, ...
        'GrayLimits', [0 1], ...
        'Symmetric', true);

    stats = graycoprops(glcm, ...
        {'Contrast', 'Energy', 'Homogeneity'});

    contrastValue = stats.Contrast;
    energyValue = stats.Energy;
    homogeneityValue = stats.Homogeneity;

    %% 4.4 Shape Feature Extraction

    props = regionprops(mask, 'Area', 'Perimeter');

    if ~isempty(props)
        areaValue = props(1).Area / numel(mask);
        perimeterValue = props(1).Perimeter / 256;
    else
        areaValue = 0;
        perimeterValue = 0;
    end

    %% 4.5 Store Feature Vector

    features(i,:) = [ ...
        meanR, ...
        meanG, ...
        meanB, ...
        contrastValue, ...
        energyValue, ...
        homogeneityValue, ...
        areaValue, ...
        perimeterValue];

    %% Display Progress

    if mod(i,100) == 0 || i == numImages
        fprintf('Processed %d / %d images\n', ...
            i, numImages);
    end

end

fprintf('\nImproved feature extraction completed!\n');

%% 5. Save Extracted Features

featureTable = array2table(features, ...
    'VariableNames', featureNames);

featureTable.Label = labels;

writetable(featureTable, ...
    fullfile(resultsFolder, ...
    'Improved_Integrated_Features.csv'));

fprintf('Feature table saved successfully.\n');

%% 6. Split Dataset: 80% Training / 20% Testing

rng(42);

cv = cvpartition(labels, 'HoldOut', 0.20);

trainIdx = training(cv);
testIdx = test(cv);

XTrain = features(trainIdx,:);
XTest = features(testIdx,:);

YTrain = labels(trainIdx);
YTest = labels(testIdx);

fprintf('\nTraining Images: %d\n', sum(trainIdx));
fprintf('Testing Images: %d\n', sum(testIdx));

%% 7. Feature Normalization

mu = mean(XTrain, 1);
sigma = std(XTrain, 0, 1);

sigma(sigma == 0) = 1;

XTrainNormalized = (XTrain - mu) ./ sigma;
XTestNormalized = (XTest - mu) ./ sigma;

%% 8. Train KNN Classifier

fprintf('\nTraining improved KNN classifier...\n');

knnModel = fitcknn( ...
    XTrainNormalized, ...
    YTrain, ...
    'NumNeighbors', 5, ...
    'Distance', 'euclidean');

fprintf('KNN training completed!\n');

%% 9. Predict Test Images

[YPred, scores] = predict(knnModel, XTestNormalized);

%% 10. Calculate Accuracy

accuracy = mean(YPred == YTest) * 100;

correctPredictions = sum(YPred == YTest);
totalTestImages = numel(YTest);

fprintf('\n========================================\n');
fprintf('IMPROVED INTEGRATED MODEL RESULTS\n');
fprintf('========================================\n');

fprintf('Correct Predictions: %d\n', correctPredictions);
fprintf('Total Test Images: %d\n', totalTestImages);
fprintf('Accuracy: %.2f%%\n', accuracy);

%% 11. Confusion Matrix

fig = figure( ...
    'Name', 'Improved Integrated KNN Confusion Matrix', ...
    'Color', 'white', ...
    'Position', [100 100 950 700]);

confusionchart(YTest, YPred);

title(sprintf( ...
    'Improved Integrated KNN - Accuracy: %.2f%%', ...
    accuracy));

exportgraphics(fig, ...
    fullfile(resultsFolder, ...
    'Improved_Integrated_Confusion_Matrix.png'), ...
    'Resolution', 300);

%% 12. Save Classification Predictions

predictionTable = table( ...
    YTest, ...
    YPred, ...
    'VariableNames', {'Actual', 'Predicted'});

writetable(predictionTable, ...
    fullfile(resultsFolder, ...
    'Improved_Integrated_Predictions.csv'));

%% 13. Save Improved KNN Model

save(fullfile(modelsFolder, ...
    'Improved_Integrated_KNN_Model.mat'), ...
    'knnModel', ...
    'mu', ...
    'sigma', ...
    'accuracy', ...
    'featureNames', ...
    'trainIdx', ...
    'testIdx');

fprintf('\nImproved KNN model saved successfully.\n');
%% 14. Compare Previous and Improved Models

previousAccuracy = 86.89;

accuracyDifference = accuracy - previousAccuracy;

fprintf('\n========================================\n');
fprintf('MODEL COMPARISON\n');
fprintf('========================================\n');

fprintf('Previous Model Accuracy: %.2f%%\n', ...
    previousAccuracy);

fprintf('Improved Model Accuracy: %.2f%%\n', ...
    accuracy);

fprintf('Accuracy Difference: %+.2f percentage points\n', ...
    accuracyDifference);

if accuracyDifference > 0
    fprintf('Improved model achieved higher accuracy.\n');
elseif accuracyDifference < 0
    fprintf('Improved model achieved lower accuracy.\n');
else
    fprintf('Both models achieved similar accuracy.\n');
end

fprintf('\n========================================\n');
fprintf('ALL PROCESSING COMPLETED SUCCESSFULLY!\n');
fprintf('========================================\n');

