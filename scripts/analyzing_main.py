from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import tifffile
from pandas import DataFrame
from roi_rectangle import RoiRectangle

from QoraFlow.analyzer.core import DataAnalyzer
from QoraFlow.analyzer.draw_figure import (
    draw_com_diff_figure,
    draw_com_figure,
    draw_intensity_diff_figure,
    draw_intensity_figure,
    patch_rectangle,
)
from QoraFlow.config import ConfigManager, ExpConfig
from QoraFlow.filesystem import get_run_scan_dir, make_run_scan_dir
from QoraFlow.gui.roi_core import RoiSelector
from QoraFlow.logger import Logger, setup_logger


def main() -> None:
    """Entry point"""
    ConfigManager.initialize("config.yaml")
    config: ExpConfig = ConfigManager.load_config()
    logger: Logger = setup_logger()
    suffix: str = "LND"  # integrating_main.py writes _LND and _raw
    run_nums: list[int] = config.runs
    logger.info(f"Data Analysing run={run_nums}")
    for run_num in run_nums:
        scan_num: int = 1
        now = datetime.now()
        roi_name: str = now.strftime("%Y%m%d_%H%M%S")

        processed_dir: Path = config.path.processed_dir
        file_name: str = f"run={run_num:0>4}_scan={scan_num:0>4}"
        if suffix:
            file_name += f"_{suffix}"
        npz_file: Path = get_run_scan_dir(
            processed_dir, run_num, scan_num, sub_path=file_name
        ).with_suffix(".npz")
        logger.info(f"NPZ file: {npz_file}")

        if not npz_file.exists():
            err_msg: str = f"The file {npz_file} does not exist."
            logger.error(err_msg)
            raise FileNotFoundError(err_msg)

        logger.info(f"Run DataAnalyzer run={run_num:0>3} scan={scan_num:0>3}")

        # Initialize MeanDataProcessor
        processor: DataAnalyzer = DataAnalyzer(npz_file)
        poff_images: npt.NDArray | None = processor.poff_images
        pon_images: npt.NDArray | None = processor.pon_images
        shown = poff_images if poff_images is not None else pon_images

        # Select ROI using GUI
        if not (roi := RoiSelector().select_roi(np.log1p(shown.mean(axis=0)))):
            err_msg: str = f"No ROI Rectangle Set for run={run_num}, scan={scan_num}"
            logger.error(err_msg)
            raise ValueError(err_msg)

        logger.info(f"ROI rectangle: {roi}")
        roi_rect: RoiRectangle = RoiRectangle.from_tuple(roi)

        # Analyze data within the selected ROI
        data_df: DataFrame = processor.analyze_by_roi(
            roi_rect,
            background=config.param.com_background,
            edge_width=config.param.com_edge_width,
        )

        # Define save directory
        output_dir: Path = make_run_scan_dir(
            config.path.output_dir, run_num, scan_num, sub_path=roi_name
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save Images and Data
        data_file: Path = output_dir / "data.csv"
        data_df.to_csv(data_file)
        logger.info(f"Saved CSV '{data_file}'")

        # A pump-off run has no 'pon' images; skip the files of a missing state
        images_to_save = {}
        for state, images in (("poff", poff_images), ("pon", pon_images)):
            if images is not None:
                images_to_save[f"{state}.tif"] = images
                images_to_save[f"roi_{state}.tif"] = roi_rect.slice(images)
        for filename, image_data in images_to_save.items():
            file_path = output_dir / filename
            tifffile.imwrite(file_path, image_data.astype(np.float32))
            logger.info(f"Saved TIF '{file_path}'")

        # Save Figures
        figures_to_save = {
            "log_image.png": patch_rectangle(np.log1p(shown.sum(axis=0)), *roi_rect.to_tuple()),
            "delay-intensity.png": draw_intensity_figure(data_df),
            "delay-intensity_diff.png": draw_intensity_diff_figure(data_df),
            "delay-com.png": draw_com_figure(data_df),
            "delay-com_diff.png": draw_com_diff_figure(data_df),
        }
        for filename, fig in figures_to_save.items():
            file_path = output_dir / filename
            fig.savefig(file_path)
            logger.info(f"Saved PNG '{file_path}'")

        logger.info(f"Run DataAnalyzer run={run_num:0>3} scan={scan_num:0>3} is Done.")
        plt.close("all")


if __name__ == "__main__":
    main()
