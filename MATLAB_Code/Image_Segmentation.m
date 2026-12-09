

clc;
clear;
close all;

%% Step 1: Read Leaf Image

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);

imagesFolder = fullfile(projectFolder, 'Images');
resultsFolder = fullfile(projectFolder, 'Results');

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

img = imread(fullfile(imagesFolder, 'leaf1.jpg'));

%% Step 2: Convert RGB to HSV
hsvImg = rgb2hsv(img);

H = hsvImg(:,:,1);
S = hsvImg(:,:,2);

%% Step 3: Green Color Segmentation
mask = (H > 0.18 & H < 0.48) & (S > 0.20);

%% Step 4: Remove Small Objects
mask = bwareaopen(mask, 100);

%% Step 5: Fill Holes
mask = imfill(mask, 'holes');

%% Step 6: Keep Largest Object
mask = bwareafilt(mask, 1);

%% Step 7: Extract Leaf
segmented = img;
segmented(repmat(~mask, [1 1 3])) = 0;

%% Step 8: Display Results
figure('Name','Leaf Image Segmentation');

subplot(2,2,1);
imshow(img);
title('Original Leaf');

subplot(2,2,2);
imshow(mask);
title('Binary Mask');

subplot(2,2,3);
imshow(segmented);
title('Segmented Leaf');

subplot(2,2,4);
imshow(img);
hold on;
visboundaries(mask,'Color','r');
title('Leaf Boundary');
hold off;

%% Step 9: Save Results

% Save binary mask
imwrite(mask, fullfile(resultsFolder, ...
    'Binary_Mask.png'));

% Save segmented leaf
imwrite(segmented, fullfile(resultsFolder, ...
    'Segmented_Leaf.png'));

% Save original image
imwrite(img, fullfile(resultsFolder, ...
    'Original_Leaf.png'));

% Save figure with four results
exportgraphics(gcf, fullfile(resultsFolder, ...
    'Segmentation_Results.png'));

disp('All segmentation results saved!');