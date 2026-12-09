
clc;
clear;
close all;

%% Step 1: Set Project Folder

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);

resultsFolder = fullfile(projectFolder, 'Results');

if ~isfolder(resultsFolder)
    error('Results folder not found. Run segmentation scripts first.');
end
%% Step 2: Load Images and Masks
healthyImg = imread(fullfile(resultsFolder, ...
    'Original_Leaf.png'));

healthyMask = imread(fullfile(resultsFolder, ...
    'Binary_Mask.png'));

diseasedImg = imread(fullfile(resultsFolder, ...
    'Original_Diseased_Leaf.png'));

diseasedMask = imread(fullfile(resultsFolder, ...
    'Diseased_Binary_Mask.png'));

%% Step 3: Extract Features
healthyFeatures = extractLeafFeatures(healthyImg, healthyMask);
diseasedFeatures = extractLeafFeatures(diseasedImg, diseasedMask);

%% Step 4: Create Comparison Table
featureNames = {'MeanRed','MeanGreen','MeanBlue', ...
    'Contrast','Energy','Homogeneity', ...
    'Area','Perimeter'};

T = array2table([healthyFeatures; diseasedFeatures], ...
    'VariableNames', featureNames, ...
    'RowNames', {'Healthy','Diseased'});

disp('Leaf Feature Comparison:');
disp(T);

%% Step 5: Save Features
writetable(T, fullfile(resultsFolder, ...
    'Leaf_Features.csv'), 'WriteRowNames', true);

disp('Feature extraction completed!');

%% Local Function
function features = extractLeafFeatures(img, mask)

    % Ensure RGB image
    if size(img,3) ~= 3
        error('Input image must be RGB.');
    end

    % Convert mask to logical
    if size(mask,3) == 3
        mask = rgb2gray(mask);
    end
    mask = mask > 0;

    % Resize mask if needed
    if ~isequal(size(mask), [size(img,1), size(img,2)])
        mask = imresize(mask, ...
            [size(img,1), size(img,2)], 'nearest');
    end

    if ~any(mask(:))
        error('Leaf mask is empty.');
    end

    %% Color Features
    imgDouble = im2double(img);

    R = imgDouble(:,:,1);
    G = imgDouble(:,:,2);
    B = imgDouble(:,:,3);

    meanR = mean(R(mask));
    meanG = mean(G(mask));
    meanB = mean(B(mask));

    %% Texture Features
    grayImg = rgb2gray(img);

    % Use leaf bounding box for texture analysis
    stats = regionprops(mask, 'BoundingBox');
    [~, idx] = max(cellfun(@prod, ...
        arrayfun(@(s) s.BoundingBox(3:4), ...
        stats, 'UniformOutput', false)));

    bbox = stats(idx).BoundingBox;
    croppedGray = imcrop(grayImg, bbox);
    croppedMask = imcrop(mask, bbox);

    % Replace background with mean leaf intensity
    leafMean = mean(double(grayImg(mask)));
    croppedGray(~croppedMask) = uint8(leafMean);

    glcm = graycomatrix(croppedGray, ...
        'Offset', [0 1]);

    texture = graycoprops(glcm, ...
        {'Contrast','Energy','Homogeneity'});

    %% Shape Features
    shape = regionprops(mask, 'Area', 'Perimeter');

    areas = [shape.Area];
    [area, largestIdx] = max(areas);
    perimeter = shape(largestIdx).Perimeter;

    %% Combine Features
    features = [meanR, meanG, meanB, ...
        texture.Contrast, ...
        texture.Energy, ...
        texture.Homogeneity, ...
        area, perimeter];
end
