from lib.test.evaluation.environment import EnvSettings


def local_env_settings():
    settings = EnvSettings()

    project_root = "/path/to/project"
    data_root = "/path/to/data"

    settings.prj_dir = project_root
    settings.save_dir = f"{project_root}/output"

    settings.checkpoints_path = f"{project_root}/checkpoints/train/cstrack_vbm/cstrack_vbm_full"
    settings.network_path = settings.checkpoints_path

    settings.results_path = f"{project_root}/output/test/tracking_results"
    settings.result_plot_path = f"{project_root}/output/test/result_plots"
    settings.segmentation_path = f"{project_root}/output/test/segmentation_results"

    settings.davis_dir = ""
    settings.got10k_lmdb_path = f"{data_root}/got10k_lmdb"
    settings.got10k_path = f"{data_root}/got10k"
    settings.got_packed_results_path = ""
    settings.got_reports_path = ""

    settings.lasot_extension_subset_path = f"{data_root}/lasot_extension_subset"
    settings.lasot_lmdb_path = f"{data_root}/lasot_lmdb"
    settings.lasot_path = f"{data_root}/lasot"
    settings.lasotlang_path = f"{data_root}/lasot"

    settings.nfs_path = f"{data_root}/nfs"
    settings.otb_path = f"{data_root}/OTB2015"
    settings.otblang_path = f"{data_root}/otb_lang"
    settings.tc128_path = f"{data_root}/TC128"
    settings.tnl2k_path = f"{data_root}/tnl2k/test"
    settings.tpl_path = ""
    settings.trackingnet_path = f"{data_root}/trackingnet"
    settings.uav_path = f"{data_root}/UAV123"
    settings.vot_path = f"{data_root}/VOT2019"
    settings.youtubevos_dir = ""
    settings.tn_packed_results_path = ""

    settings.lasher_path = f"{data_root}/LaHeR/TestingSet/testingset"
    settings.lasher_dir = settings.lasher_path
    settings.vtuav_path = f"{data_root}/VTUAV/processed/test_LT"
    settings.vtuav_dir = settings.vtuav_path
    settings.rgbt234_path = f"{data_root}/RGBT234/RGB_T234"
    settings.rgbt234_dir = settings.rgbt234_path

    settings.visevent_dir = f"{data_root}/VisEvent_dataset/test_subset"
    settings.depthtrack_dir = f"{data_root}/depthtrack_test"

    return settings
