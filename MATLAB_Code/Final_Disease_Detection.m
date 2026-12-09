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
    error('Download the original dataset and prepare Classification_Dataset as documented.');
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

labels = imds.Labels;
numImages = numel(imds.Files);
classNames = categories(labels);

fprintf('\n====================================\n');
fprintf('FINAL PLANT DISEASE DETECTION\n');
fprintf('====================================\n');

fprintf('Total Images: %d\n', numImages);
disp(countEachLabel(imds));

%% 3. Split Dataset Before Augmentation

rng(42);

cv = cvpartition(labels, 'HoldOut', 0.20);

trainIdx = training(cv);
testIdx = test(cv);

trainIndices = find(trainIdx);
testIndices = find(testIdx);

numTrain = numel(trainIndices);
numTest = numel(testIndices);

fprintf('Original Training Images: %d\n', numTrain);
fprintf('Testing Images: %d\n', numTest);

%% 4. Initialize Feature Matrices

numFeatures = 8;

featureNames = { ...
    'Mean_R', ...
    'Mean_G', ...
    'Mean_B', ...
    'Contrast', ...
    'Energy', ...
    'Homogeneity', ...
    'Area_Ratio', ...
    'Perimeter_Ratio'};

% Original + flipped + rotated training images
augmentationFactor = 3;

XTrain = zeros(numTrain * augmentationFactor, ...
    numFeatures);

YTrain = repmat(labels(trainIndices), ...
    augmentationFactor, 1);

XTest = zeros(numTest, numFeatures);
YTest = labels(testIndices);

%% 5. Training Feature Extraction and Augmentation

fprintf('\nProcessing training images...\n');

for i = 1:numTrain

    img = readimage(imds, trainIndices(i));

    % Image preprocessing
    img = preprocessImage(img);

    % Original image
    XTrain(i,:) = extractFeatures(img);

    % Augmentation 1: Horizontal flipping
    flippedImg = fliplr(img);

    XTrain(i + numTrain,:) = ...
        extractFeatures(flippedImg);

    % Augmentation 2: Rotation
    angle = -15 + 30 * rand;

    rotatedImg = imrotate(img, angle, ...
        'bilinear', 'crop');

    XTrain(i + 2*numTrain,:) = ...
        extractFeatures(rotatedImg);

    if mod(i,100) == 0 || i == numTrain

        fprintf('Training: %d / %d\n', ...
            i, numTrain);

    end

end

fprintf('\nData augmentation completed!\n');

fprintf('Augmented Training Samples: %d\n', ...
    size(XTrain,1));

%% 6. Test Feature Extraction

fprintf('\nProcessing testing images...\n');

for i = 1:numTest

    img = readimage(imds, testIndices(i));

    img = preprocessImage(img);

    % No augmentation for testing images
    XTest(i,:) = extractFeatures(img);

    if mod(i,100) == 0 || i == numTest

        fprintf('Testing: %d / %d\n', ...
            i, numTest);

    end

end

%% 7. Feature Normalization

mu = mean(XTrain, 1);
sigma = std(XTrain, 0, 1);

sigma(sigma == 0) = 1;

XTrainNormalized = (XTrain - mu) ./ sigma;
XTestNormalized = (XTest - mu) ./ sigma;

fprintf('\nFeature normalization completed!\n');

%% 8. Train KNN Classifier

fprintf('\nTraining KNN classifier...\n');

knnModel = fitcknn( ...
    XTrainNormalized, ...
    YTrain, ...
    'NumNeighbors', 5, ...
    'Distance', 'euclidean');

fprintf('KNN training completed!\n');

%% 9. Predict Testing Images

[YPred, scores] = predict( ...
    knnModel, XTestNormalized);

%% 10. Calculate Accuracy

accuracy = mean(YPred == YTest) * 100;

correctPredictions = sum(YPred == YTest);

incorrectPredictions = sum(YPred ~= YTest);

%% 11. Calculate Performance Metrics

order = categorical(classNames, classNames);

C = confusionmat(YTest, YPred, ...
    'Order', order);

TP = diag(C);
FP = sum(C,1)' - TP;
FN = sum(C,2) - TP;

precision = TP ./ max(TP + FP, eps);

recall = TP ./ max(TP + FN, eps);

f1Score = 2 .* precision .* recall ./ ...
    max(precision + recall, eps);

macroPrecision = mean(precision) * 100;
macroRecall = mean(recall) * 100;
macroF1 = mean(f1Score) * 100;

%% 12. Create Performance Table

metricsTable = table( ...
    string(classNames(:)), ...
    precision * 100, ...
    recall * 100, ...
    f1Score * 100, ...
    sum(C,2), ...
    'VariableNames', { ...
    'Class', ...
    'Precision_Percent', ...
    'Recall_Percent', ...
    'F1_Score_Percent', ...
    'Test_Images'});

fprintf('\n====================================\n');
fprintf('FINAL MODEL RESULTS\n');
fprintf('====================================\n');

fprintf('Original Training Images: %d\n', numTrain);

fprintf('Augmented Training Samples: %d\n', ...
    size(XTrain,1));

fprintf('Testing Images: %d\n', numTest);

fprintf('Correct Predictions: %d\n', ...
    correctPredictions);

fprintf('Incorrect Predictions: %d\n', ...
    incorrectPredictions);

fprintf('Accuracy: %.2f%%\n', accuracy);

fprintf('Macro Precision: %.2f%%\n', ...
    macroPrecision);

fprintf('Macro Recall: %.2f%%\n', ...
    macroRecall);

fprintf('Macro F1-score: %.2f%%\n', ...
    macroF1);

disp(metricsTable);

%% 13. Confusion Matrix

fig1 = figure( ...
    'Name', 'Final KNN Confusion Matrix', ...
    'Color', 'white', ...
    'Position', [100 100 950 700]);

cm = confusionchart(C, classNames);

cm.Title = sprintf( ...
    'Final KNN Model - Accuracy: %.2f%%', ...
    accuracy);

cm.XLabel = 'Predicted Class';
cm.YLabel = 'Actual Class';

cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';

exportgraphics(fig1, ...
    fullfile(resultsFolder, ...
    'Final_Confusion_Matrix.png'), ...
    'Resolution', 300);

%% 14. Performance Metrics Visualization

fig2 = figure( ...
    'Name', 'Final Performance Metrics', ...
    'Color', 'white', ...
    'Position', [100 100 1000 600]);

metricValues = [ ...
    precision * 100, ...
    recall * 100, ...
    f1Score * 100];

bar(metricValues);

set(gca, 'XTick', 1:numel(classNames), ...
    'XTickLabel', classNames, ...
    'TickLabelInterpreter', 'none');

ylabel('Performance (%)');

title('Precision, Recall and F1-score');

legend('Precision', 'Recall', 'F1-score', ...
    'Location', 'southoutside', ...
    'Orientation', 'horizontal');

ylim([0 100]);
grid on;

exportgraphics(fig2, ...
    fullfile(resultsFolder, ...
    'Final_Performance_Metrics.png'), ...
    'Resolution', 300);

%% 15. Compare All Models

modelNames = { ...
    'Without Segmentation', ...
    'HSV Segmentation', ...
    'Final Enhanced Model'};

modelAccuracies = [86.89, 84.56, accuracy];

fig3 = figure( ...
    'Name', 'Model Accuracy Comparison', ...
    'Color', 'white', ...
    'Position', [100 100 1000 600]);

bar(modelAccuracies);

set(gca, 'XTick', 1:3, ...
    'XTickLabel', modelNames);

ylabel('Accuracy (%)');

title('Comparison of KNN Classification Models');

ylim([0 110]);
grid on;

for i = 1:3

    text(i, modelAccuracies(i) + 2, ...
        sprintf('%.2f%%', modelAccuracies(i)), ...
        'HorizontalAlignment', 'center', ...
        'FontWeight', 'bold');

end

exportgraphics(fig3, ...
    fullfile(resultsFolder, ...
    'Final_Model_Comparison.png'), ...
    'Resolution', 300);

%% 16. Save Results

writetable(metricsTable, ...
    fullfile(resultsFolder, ...
    'Final_Performance_Metrics.csv'));

predictionTable = table( ...
    datasetKeys(imds.Files(testIndices)), ...
    YTest, YPred, ...
    'VariableNames', ...
    {'Image_Path','Actual','Predicted'});

writetable(predictionTable, ...
    fullfile(resultsFolder, ...
    'Final_Predictions.csv'));

summaryTable = table( ...
    accuracy, ...
    macroPrecision, ...
    macroRecall, ...
    macroF1, ...
    correctPredictions, ...
    incorrectPredictions);

writetable(summaryTable, ...
    fullfile(resultsFolder, ...
    'Final_Model_Summary.csv'));

datasetFiles = cellstr(datasetKeys(imds.Files));

save(fullfile(modelsFolder, ...
    'Final_KNN_Model.mat'), ...
    'knnModel', ...
    'mu', ...
    'sigma', ...
    'accuracy', ...
    'precision', ...
    'recall', ...
    'f1Score', ...
    'macroPrecision', ...
    'macroRecall', ...
    'macroF1', ...
    'featureNames', ...
    'trainIdx', ...
    'testIdx', ...
    'classNames', ...
    'datasetFiles', ...
    'C');

fprintf('\n====================================\n');
fprintf('ALL PROCESSING COMPLETED SUCCESSFULLY!\n');
fprintf('Results saved in Results folder.\n');
fprintf('Model saved in Models folder.\n');
fprintf('====================================\n');

%% Local Function 1: Image Preprocessing

function img = preprocessImage(img)

    % Ensure RGB format
    if size(img,3) == 1

        img = repmat(img, [1 1 3]);

    end

    % Image resizing
    img = imresize(img, [256 256]);

    % Image normalization
    img = im2double(img);

    % Noise reduction using Median Filter
    for c = 1:3

        img(:,:,c) = medfilt2( ...
            img(:,:,c), [3 3], 'symmetric');

    end

end

%% Local Function 2: Feature Extraction

function features = extractFeatures(img)

    %% HSV Image Segmentation

    hsvImg = rgb2hsv(img);

    H = hsvImg(:,:,1);
    S = hsvImg(:,:,2);
    V = hsvImg(:,:,3);

    greenMask = ...
        (H >= 0.16) & (H <= 0.48) & ...
        (S > 0.18) & (V > 0.08);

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

    %% Color Features

    R = img(:,:,1);
    G = img(:,:,2);
    B = img(:,:,3);

    meanR = mean(R(mask));
    meanG = mean(G(mask));
    meanB = mean(B(mask));

    %% Texture Features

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

    %% Shape Features

    props = regionprops(mask, ...
        'Area', 'Perimeter');

    if ~isempty(props)

        areaValue = props(1).Area / numel(mask);

        perimeterValue = props(1).Perimeter / 256;

    else

        areaValue = 0;
        perimeterValue = 0;

    end

    %% Combine Eight Features

    features = [ ...
        meanR, ...
        meanG, ...
        meanB, ...
        stats.Contrast, ...
        stats.Energy, ...
        stats.Homogeneity, ...
        areaValue, ...
        perimeterValue];

end

%% Local Function 3: Portable Dataset Identifiers

function keys = datasetKeys(files)
    files = replace(string(files(:)), char(92), '/');
    keys = strings(size(files));
    for i = 1:numel(files)
        parts = split(files(i), '/');
        if numel(parts) < 2
            error('Dataset path must include a class folder and filename.');
        end
        keys(i) = parts(end-1) + "/" + parts(end);
    end
end
