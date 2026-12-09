
function [predictedName, voteScore, bestK, accuracy] = ...
    Web_Disease_Detection(imagePath, outputFolder)

%% 1. Project Paths

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);

modelsFolder = fullfile(projectFolder, 'Models');

if ~isfolder(outputFolder)
    mkdir(outputFolder);
end

%% 2. Load Optimized KNN Model

model = load(fullfile(modelsFolder, ...
    'Optimized_KNN_Model.mat'));

knnModel = model.knnModel;
mu = model.mu;
sigma = model.sigma;
bestK = model.bestK;
accuracy = model.accuracy;

%% 3. Load Uploaded Image

originalImg = imread(imagePath);

if size(originalImg,3) == 1
    originalImg = repmat(originalImg, [1 1 3]);
end

if size(originalImg,3) > 3
    originalImg = originalImg(:,:,1:3);
end

%% 4. Image Preprocessing

originalImg = imresize(originalImg, [256 256]);

img = im2double(originalImg);

for c = 1:3

    img(:,:,c) = medfilt2( ...
        img(:,:,c), [3 3], 'symmetric');

end

%% 5. HSV Segmentation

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

%% 6. Create Segmented Image

segmentedImg = img;

for c = 1:3

    channel = segmentedImg(:,:,c);
    channel(~mask) = 0;
    segmentedImg(:,:,c) = channel;

end

%% 7. Color Feature Extraction

R = img(:,:,1);
G = img(:,:,2);
B = img(:,:,3);

meanR = mean(R(mask));
meanG = mean(G(mask));
meanB = mean(B(mask));

%% 8. Texture Feature Extraction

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

%% 9. Shape Feature Extraction

props = regionprops(mask, ...
    'Area', 'Perimeter');

if ~isempty(props)

    areaValue = props(1).Area / numel(mask);

    perimeterValue = props(1).Perimeter / 256;

else

    areaValue = 0;
    perimeterValue = 0;

end

%% 10. Combine and Normalize Features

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

%% 11. Optimized KNN Classification

[predictedLabel, scores] = predict( ...
    knnModel, normalizedFeatures);

predictedIndex = find( ...
    knnModel.ClassNames == predictedLabel, 1);

voteScore = scores(predictedIndex) * 100;

predictedName = erase( ...
    string(predictedLabel), 'Tomato_');

predictedName = replace(predictedName, '_', ' ');

predictedName = char(predictedName);

%% 12. Create Leaf Boundary Image

boundary = bwperim(mask);

boundary = imdilate(boundary, strel('disk', 1));

boundaryImg = im2double(originalImg);

redChannel = boundaryImg(:,:,1);
greenChannel = boundaryImg(:,:,2);
blueChannel = boundaryImg(:,:,3);

redChannel(boundary) = 0;
greenChannel(boundary) = 1;
blueChannel(boundary) = 0;

boundaryImg(:,:,1) = redChannel;
boundaryImg(:,:,2) = greenChannel;
boundaryImg(:,:,3) = blueChannel;

%% 13. Save Images for Web Application

imwrite(originalImg, ...
    fullfile(outputFolder, 'original.png'));

imwrite(img, ...
    fullfile(outputFolder, 'preprocessed.png'));

imwrite(mask, ...
    fullfile(outputFolder, 'mask.png'));

imwrite(segmentedImg, ...
    fullfile(outputFolder, 'segmented.png'));

imwrite(boundaryImg, ...
    fullfile(outputFolder, 'boundary.png'));

end

