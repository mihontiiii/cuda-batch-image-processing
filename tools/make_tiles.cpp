// Builds a dataset of small images by tiling the source images and adding flipped/rotated variants
#include <opencv2/opencv.hpp>
#include <cstdio>
#include <string>

int main(int argc, char **argv)
{
    if (argc < 4)
    {
        printf("Usage: make_tiles.exe <output_dir> <tile_size> <image1> [image2 ...]\n");
        return 1;
    }
    std::string outDir = argv[1];
    int tile = atoi(argv[2]);
    int count = 0;
    for (int a = 3; a < argc; ++a)
    {
        cv::Mat img = cv::imread(argv[a], cv::IMREAD_COLOR);
        if (img.empty()) { printf("Cannot read %s\n", argv[a]); continue; }
        std::string base = argv[a];
        base = base.substr(base.find_last_of('/') + 1);
        base = base.substr(0, base.find_last_of('.'));
        for (int y = 0; y + tile <= img.rows; y += tile)
            for (int x = 0; x + tile <= img.cols; x += tile)
            {
                cv::Mat t = img(cv::Rect(x, y, tile, tile)).clone();
                cv::Mat v[4];
                v[0] = t;
                cv::flip(t, v[1], 1);
                cv::rotate(t, v[2], cv::ROTATE_90_CLOCKWISE);
                cv::rotate(t, v[3], cv::ROTATE_180);
                for (int i = 0; i < 4; ++i)
                {
                    char name[512];
                    snprintf(name, sizeof(name), "%s/%s_y%04d_x%04d_v%d.png", outDir.c_str(), base.c_str(), y, x, i);
                    cv::imwrite(name, v[i]);
                    count++;
                }
            }
    }
    printf("Created %d tiles in %s\n", count, outDir.c_str());
    return 0;
}
