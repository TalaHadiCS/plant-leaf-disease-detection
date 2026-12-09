
clc;
clear;
close all;

%% 1. Project Paths

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);

datasetFolder = fullfile(projectFolder, 'Classification_Dataset');
resultsFolder = fullfile(projectFolder, 'Results');
modelsFolder = fullfile(projectFolder, 'Models');

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end
if ~isfolder(modelsFolder)
    mkdir(modelsFolder);
end
if ~isfolder(datasetFolder)
    error('Download the original dataset and prepare Classification_Dataset as documented.');
end

%% 2. Load Previous Model Information

previousModel = load(fullfile(modelsFolder, 'Final_KNN_Model.mat'));

%% 3. Load Dataset

imds = imageDatastore(datasetFolder, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

% Compare portable class/file identifiers and restore original order.
currentKeys = datasetKeys(imds.Files);
previousKeys = datasetKeys(previousModel.datasetFiles);

if numel(unique(currentKeys)) ~= numel(currentKeys) || ...
        numel(unique(previousKeys)) ~= numel(previousKeys)
    error('Duplicate dataset identifiers found.');
end

[found, originalOrder] = ismember(previousKeys, currentKeys);
if numel(currentKeys) ~= numel(previousKeys) || ~all(found)
    error('Dataset must contain exactly the original image filenames and classes.');
end

imds = subset(imds, originalOrder);
labels = imds.Labels;
classNames = categories(labels);

%% 4. Preserve Original Train-Test Split

trainIdx = previousModel.trainIdx;
testIdx = previousModel.testIdx;

trainIndices = find(trainIdx);
testIndices = find(testIdx);

numTrain = numel(trainIndices);
numTest = numel(testIndices);

fprintf('\n====================================\n');
fprintf('OPTIMIZED PLANT DISEASE DETECTION\n');
fprintf('====================================\n');

fprintf('Total Images: %d\n', numel(labels));
fprintf('Training Images: %d\n', numTrain);
fprintf('Testing Images: %d\n', numTest);

%% 5. Initialize Feature Matrices

rng(42);

numFeatures = 8;
augmentationFactor = 3;

featureNames = { ...
    'Mean_R', ...
    'Mean_G', ...
    'Mean_B', ...
    'Contrast', ...
    'Energy', ...
    'Homogeneity', ...
    'Area_Ratio', ...
    'Perimeter_Ratio'};

XTrain = zeros(numTrain * augmentationFactor, ...
    numFeatures);

originalTrainLabels = labels(trainIndices);

YTrain = repmat(originalTrainLabels, ...
    augmentationFactor, 1);

XTest = zeros(numTest, numFeatures);
YTest = labels(testIndices);

%% 6. Training Preprocessing and Augmentation

fprintf('\nProcessing training images...\n');

for i = 1:numTrain

    img = readimage(imds, trainIndices(i));

    img = preprocessImage(img);

    % Original image
    XTrain(i,:) = extractFeatures(img);

    % Horizontal flipping
    flippedImg = fliplr(img);

    XTrain(i + numTrain,:) = ...
        extractFeatures(flippedImg);

    % Random rotation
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

fprintf('Total Augmented Samples: %d\n', ...
    size(XTrain,1));

%% 7. Extract Testing Features

fprintf('\nProcessing testing images...\n');

for i = 1:numTest

    img = readimage(imds, testIndices(i));

    img = preprocessImage(img);

    XTest(i,:) = extractFeatures(img);

    if mod(i,100) == 0 || i == numTest

        fprintf('Testing: %d / %d\n', ...
            i, numTest);

    end

end

%% 8. Five-Fold Cross-Validation

fprintf('\n====================================\n');
fprintf('KNN HYPERPARAMETER OPTIMIZATION\n');
fprintf('====================================\n');

rng(42);

numFolds = 5;

cv = cvpartition(originalTrainLabels, ...
    'KFold', numFolds);

kValues = [1 3 5 7 9 11 15];

cvAccuracies = zeros(numel(kValues), ...
    numFolds);

%% 9. Evaluate Different K Values

for fold = 1:numFolds

    fprintf('\nCross-Validation Fold %d / %d\n', ...
        fold, numFolds);

    foldTrainOriginal = training(cv, fold);
    foldValOriginal = test(cv, fold);

    % Keep augmented copies together
    foldTrain = repmat(foldTrainOriginal, ...
        augmentationFactor, 1);

    % Validate using original images only
    validationIndices = find(foldValOriginal);

    XFoldTrain = XTrain(foldTrain,:);
    YFoldTrain = YTrain(foldTrain);

    XFoldVal = XTrain(validationIndices,:);
    YFoldVal = originalTrainLabels(validationIndices);

    % Normalize using fold training data only
    foldMu = mean(XFoldTrain, 1);
    foldSigma = std(XFoldTrain, 0, 1);

    foldSigma(foldSigma == 0) = 1;

    XFoldTrain = ...
        (XFoldTrain - foldMu) ./ foldSigma;

    XFoldVal = ...
        (XFoldVal - foldMu) ./ foldSigma;

    for j = 1:numel(kValues)

        currentK = kValues(j);

        tempModel = fitcknn( ...
            XFoldTrain, ...
            YFoldTrain, ...
            'NumNeighbors', currentK, ...
            'Distance', 'euclidean');

        foldPrediction = predict( ...
            tempModel, XFoldVal);

        cvAccuracies(j,fold) = ...
            mean(foldPrediction == YFoldVal) * 100;

        fprintf('K = %d | Accuracy = %.2f%%\n', ...
            currentK, cvAccuracies(j,fold));

    end

end

%% 10. Select Best K

meanCVAccuracy = mean(cvAccuracies, 2);

[bestCVAccuracy, bestIndex] = ...
    max(meanCVAccuracy);

bestK = kValues(bestIndex);

fprintf('\n====================================\n');
fprintf('OPTIMIZATION RESULTS\n');
fprintf('====================================\n');

optimizationTable = table( ...
    kValues(:), ...
    meanCVAccuracy, ...
    'VariableNames', ...
    {'K_Value','Cross_Validation_Accuracy'});

disp(optimizationTable);

fprintf('Best K: %d\n', bestK);

fprintf('Best Cross-Validation Accuracy: %.2f%%\n', ...
    bestCVAccuracy);

%% 11. Final Feature Normalization

mu = mean(XTrain, 1);
sigma = std(XTrain, 0, 1);

sigma(sigma == 0) = 1;

XTrainNormalized = (XTrain - mu) ./ sigma;

XTestNormalized = (XTest - mu) ./ sigma;

%% 12. Train Optimized KNN Model

fprintf('\nTraining optimized KNN model...\n');

knnModel = fitcknn( ...
    XTrainNormalized, ...
    YTrain, ...
    'NumNeighbors', bestK, ...
    'Distance', 'euclidean');

%% 13. Test Optimized Model

[YPred, scores] = predict( ...
    knnModel, XTestNormalized);

accuracy = mean(YPred == YTest) * 100;

correctPredictions = sum(YPred == YTest);

incorrectPredictions = sum(YPred ~= YTest);

%% 14. Calculate Performance Metrics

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

%% 15. Display Final Results

fprintf('\n====================================\n');
fprintf('OPTIMIZED MODEL RESULTS\n');
fprintf('====================================\n');

fprintf('Best K: %d\n', bestK);

fprintf('Training Samples: %d\n', ...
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

%% 16. Cross-Validation Visualization

fig1 = figure( ...
    'Name', 'KNN Optimization', ...
    'Color', 'white', ...
    'Position', [100 100 950 600]);

plot(kValues, meanCVAccuracy, ...
    '-o', ...
    'LineWidth', 2, ...
    'MarkerSize', 8, ...
    'Color', [0.1 0.4 0.7]);

hold on;

plot(bestK, bestCVAccuracy, ...
    'ro', ...
    'MarkerSize', 12, ...
    'LineWidth', 2);

xlabel('Number of Neighbors (K)');
ylabel('Cross-Validation Accuracy (%)');

title('KNN Hyperparameter Optimization');

xticks(kValues);

legend('Mean Validation Accuracy', ...
    'Best K', ...
    'Location', 'best');

grid on;

set(gca, ...
    'Color', 'white', ...
    'XColor', 'black', ...
    'YColor', 'black', ...
    'FontSize', 12);

set(get(gca,'Title'), 'Color', 'black');

exportgraphics(fig1, ...
    fullfile(resultsFolder, ...
    'Optimized_K_Selection.png'), ...
    'Resolution', 300);

%% 17. Confusion Matrix

fig2 = figure( ...
    'Name', 'Optimized Confusion Matrix', ...
    'Color', 'white', ...
    'Position', [100 100 950 700]);

displayNames = { ...
    'Early Blight', ...
    'Late Blight', ...
    'Healthy'};

cm = confusionchart(C, displayNames);

cm.Title = sprintf( ...
    'Optimized KNN: K = %d | Accuracy = %.2f%%', ...
    bestK, accuracy);

cm.XLabel = 'Predicted Class';
cm.YLabel = 'Actual Class';

cm.RowSummary = 'row-normalized';
cm.ColumnSummary = 'column-normalized';

cm.FontColor = 'black';
cm.FontSize = 12;

exportgraphics(fig2, ...
    fullfile(resultsFolder, ...
    'Optimized_Confusion_Matrix.png'), ...
    'Resolution', 300);

%% 18. Performance Metrics Chart

fig3 = figure( ...
    'Name', 'Optimized Performance Metrics', ...
    'Color', 'white', ...
    'Position', [100 100 1000 600]);

metricValues = [ ...
    precision * 100, ...
    recall * 100, ...
    f1Score * 100];

bar(metricValues);

set(gca, ...
    'XTick', 1:numel(classNames), ...
    'XTickLabel', displayNames, ...
    'Color', 'white', ...
    'XColor', 'black', ...
    'YColor', 'black', ...
    'FontSize', 12);

ylabel('Performance (%)');

title('Optimized Model Performance');

set(get(gca,'Title'), 'Color', 'black');

lgd = legend('Precision', 'Recall', 'F1-score', ...
    'Location', 'southoutside', ...
    'Orientation', 'horizontal');

lgd.TextColor = 'black';
lgd.Color = 'white';

ylim([0 100]);
grid on;

exportgraphics(fig3, ...
    fullfile(resultsFolder, ...
    'Optimized_Performance_Metrics.png'), ...
    'Resolution', 300);

%% 19. Compare All Models

modelNames = { ...
    'Without Segmentation', ...
    'HSV Segmentation', ...
    'Enhanced KNN', ...
    'Optimized KNN'};

modelAccuracies = [ ...
    86.89, ...
    84.56, ...
    previousModel.accuracy, ...
    accuracy];

fig4 = figure( ...
    'Name', 'All Models Comparison', ...
    'Color', 'white', ...
    'Position', [100 100 1100 650]);

bar(modelAccuracies, ...
    'FaceColor', [0.2 0.5 0.75]);

set(gca, ...
    'XTick', 1:4, ...
    'XTickLabel', modelNames, ...
    'Color', 'white', ...
    'XColor', 'black', ...
    'YColor', 'black', ...
    'FontSize', 11);

ylabel('Accuracy (%)');

title('Comparison of KNN Models');

set(get(gca,'Title'), 'Color', 'black');

ylim([0 110]);
grid on;

for i = 1:4

    text(i, modelAccuracies(i) + 2, ...
        sprintf('%.2f%%', modelAccuracies(i)), ...
        'HorizontalAlignment', 'center', ...
        'FontWeight', 'bold', ...
        'Color', 'black');

end

exportgraphics(fig4, ...
    fullfile(resultsFolder, ...
    'Optimized_Model_Comparison.png'), ...
    'Resolution', 300);

%% 20. Save All Results

writetable(optimizationTable, ...
    fullfile(resultsFolder, ...
    'Optimized_K_Selection.csv'));

writetable(metricsTable, ...
    fullfile(resultsFolder, ...
    'Optimized_Performance_Metrics.csv'));

predictionTable = table( ...
    datasetKeys(imds.Files(testIndices)), ...
    YTest, ...
    YPred, ...
    'VariableNames', ...
    {'Image_Path','Actual','Predicted'});

writetable(predictionTable, ...
    fullfile(resultsFolder, ...
    'Optimized_Predictions.csv'));

summaryTable = table( ...
    bestK, ...
    bestCVAccuracy, ...
    accuracy, ...
    macroPrecision, ...
    macroRecall, ...
    macroF1, ...
    correctPredictions, ...
    incorrectPredictions);

writetable(summaryTable, ...
    fullfile(resultsFolder, ...
    'Optimized_Model_Summary.csv'));

datasetFiles = cellstr(datasetKeys(imds.Files));

save(fullfile(modelsFolder, ...
    'Optimized_KNN_Model.mat'), ...
    'knnModel', ...
    'bestK', ...
    'bestCVAccuracy', ...
    'kValues', ...
    'cvAccuracies', ...
    'meanCVAccuracy', ...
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
fprintf('OPTIMIZATION COMPLETED SUCCESSFULLY!\n');
fprintf('Results saved in Results; model saved in Models.\n');
fprintf('====================================\n');

%% Local Function 1: Image Preprocessing

function img = preprocessImage(img)

    if size(img,3) == 1

        img = repmat(img, [1 1 3]);

    end

    % Image resizing
    img = imresize(img, [256 256]);

    % Image normalization
    img = im2double(img);

    % Noise reduction
    for c = 1:3

        img(:,:,c) = medfilt2( ...
            img(:,:,c), [3 3], 'symmetric');

    end

end

%% Local Function 2: Feature Extraction

function features = extractFeatures(img)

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
