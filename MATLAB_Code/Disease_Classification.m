

clc;
clear;
close all;

%% Step 1: Project Folders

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

if ~isfolder(modelsFolder)
    mkdir(modelsFolder);
end

%% Step 2: Load Dataset
imds = imageDatastore(datasetFolder, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

disp('Dataset Information:');
disp(countEachLabel(imds));

%% Step 3: Extract Features
numImages = numel(imds.Files);

features = zeros(numImages, 6);

labels = imds.Labels;

for i = 1:numImages

    img = readimage(imds, i);

    img = imresize(img, [256 256]);

    if size(img, 3) == 1
        img = repmat(img, [1 1 3]);
    end

    %% Color Features
    imgDouble = im2double(img);

    R = imgDouble(:,:,1);
    G = imgDouble(:,:,2);
    B = imgDouble(:,:,3);

    meanR = mean(R(:));
    meanG = mean(G(:));
    meanB = mean(B(:));

    %% Texture Features
    grayImg = rgb2gray(img);

    glcm = graycomatrix(grayImg, ...
        'Offset', [0 1]);

    stats = graycoprops(glcm, ...
        {'Contrast','Energy','Homogeneity'});

    features(i,:) = [ ...
        meanR, meanG, meanB, ...
        stats.Contrast, ...
        stats.Energy, ...
        stats.Homogeneity];

end

disp('Feature extraction completed!');

%% Step 4: Split Dataset
rng(42);

cv = cvpartition(labels, 'HoldOut', 0.20);

XTrain = features(training(cv), :);
YTrain = labels(training(cv));

XTest = features(test(cv), :);
YTest = labels(test(cv));

%% Step 5: Normalize Features
mu = mean(XTrain, 1);
sigma = std(XTrain, 0, 1);

sigma(sigma == 0) = 1;

XTrain = (XTrain - mu) ./ sigma;
XTest = (XTest - mu) ./ sigma;

%% Step 6: Train KNN Model
knnModel = fitcknn(XTrain, YTrain, ...
    'NumNeighbors', 5, ...
    'Distance', 'euclidean');

disp('KNN training completed!');

%% Step 7: Predict Test Images
YPred = predict(knnModel, XTest);

%% Step 8: Calculate Accuracy
accuracy = mean(YPred == YTest) * 100;

fprintf('Classification Accuracy: %.2f%%\n', accuracy);

%% Step 9: Confusion Matrix
figure('Name', 'Disease Classification Results');

confusionchart(YTest, YPred);

title('KNN Confusion Matrix');

exportgraphics(gcf, fullfile(resultsFolder, ...
    'KNN_Confusion_Matrix.png'));

%% Step 10: Save Results

resultsTable = table(YTest, YPred, ...
    'VariableNames', {'Actual','Predicted'});

writetable(resultsTable, fullfile(resultsFolder, ...
    'Classification_Predictions.csv'));

save(fullfile(modelsFolder, 'KNN_Model.mat'), ...
    'knnModel', 'mu', 'sigma');

disp('Disease classification completed!');
