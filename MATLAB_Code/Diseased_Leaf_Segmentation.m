
clc;
clear;
close all;

%% Step 1: Read Diseased Leaf Image

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);

imagesFolder = fullfile(projectFolder, 'Images');
resultsFolder = fullfile(projectFolder, 'Results');

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

img = imread(fullfile(imagesFolder, ...
    'diseased_leaf.jpg'));
%% Step 2: Resize Image
img = imresize(img, [256 256]);

%% Step 3: Convert RGB to HSV
hsvImg = rgb2hsv(img);

H = hsvImg(:,:,1);
S = hsvImg(:,:,2);

%% Step 4: Color-Based Segmentation
% Detect colored leaf regions
mask = S > 0.20;

%% Step 5: Morphological Operations
% Remove small objects
mask = bwareaopen(mask, 50);

% Connect nearby regions
se = strel('disk', 5);
mask = imclose(mask, se);

% Fill holes inside the leaf
mask = imfill(mask, 'holes');

%% Step 6: Keep Largest Object
mask = bwareafilt(mask, 1);

%% Step 7: Extract Diseased Leaf
segmented = img;
segmented(repmat(~mask, [1 1 3])) = 0;

%% Step 8: Display Results
figure('Name','Diseased Leaf Segmentation');

subplot(2,2,1);
imshow(img);
title('Original Diseased Leaf');

subplot(2,2,2);
imshow(mask);
title('Binary Mask');

subplot(2,2,3);
imshow(segmented);
title('Segmented Diseased Leaf');

subplot(2,2,4);
imshow(img);
hold on;
visboundaries(mask,'Color','r');
title('Leaf Boundary');
hold off;

%% Step 9: Save Results

imwrite(img, fullfile(resultsFolder, ...
    'Original_Diseased_Leaf.png'));

imwrite(mask, fullfile(resultsFolder, ...
    'Diseased_Binary_Mask.png'));

imwrite(segmented, fullfile(resultsFolder, ...
    'Segmented_Diseased_Leaf.png'));

exportgraphics(gcf, fullfile(resultsFolder, ...
    'Diseased_Segmentation_Results.png'));