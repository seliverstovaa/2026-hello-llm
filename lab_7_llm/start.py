"""
Starter for demonstration of laboratory work.
"""

# pylint: disable=too-many-locals, undefined-variable, unused-import


import json
from pathlib import Path

from admin_utils.constants import DEVICE, GLOBAL_BATCH_SIZE_TEST, GLOBAL_MAX_LENGTH
from core_utils.llm.time_decorator import report_time
from lab_7_llm.main import LLMPipeline, RawDataImporter, RawDataPreprocessor, TaskDataset
from core_utils.project.lab_settings import LabSettings


@report_time
def main() -> None:
    """
    Run the translation pipeline.
    """
    parametrs = LabSettings.parameters()
    importer = RawDataImporter(parametrs["dataset"])
    importer.obtain()
    if importer.raw_data is None:
        raise ValueError('"importer.raw_data" is None')

    preprocessor = RawDataPreprocessor(importer.raw_data)

    preprocessor.transform()

    dataset = TaskDataset(preprocessor.data.iloc[: 100])

    pipeline = LLMPipeline(parametrs['model'], dataset,
                           GLOBAL_MAX_LENGTH, GLOBAL_BATCH_SIZE_TEST, DEVICE)

    result = preprocessor.analyze()
    assert result is not None, "Demo does not work correctly"


if __name__ == "__main__":
    main()
