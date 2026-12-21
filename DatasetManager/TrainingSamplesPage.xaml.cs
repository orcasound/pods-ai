// Copyright (c) PODS-AI contributors
// SPDX-License-Identifier: MIT

using Newtonsoft.Json.Linq;
using System.Windows;

namespace DatasetManager
{
    /// <summary>
    /// Interaction logic for TrainingSamplesPage.xaml
    /// </summary>
    public partial class TrainingSamplesPage : SamplesPageBase
    {
        protected override LogViewerControl LogViewer => LogViewerControl;
        protected override SamplesGridControl SamplesGrid => SamplesGridControl;
        protected override string WavFolderPath => @"output\wav";

        private string GetStartTimePSTStringForPastDays(int days)
        {
            TimeZoneInfo pacificZone = TimeZoneInfo.FindSystemTimeZoneById("Pacific Standard Time");
            DateTimeOffset pastDaysAgoPacific =
                TimeZoneInfo.ConvertTime(DateTimeOffset.UtcNow, pacificZone)
                .AddDays(-days);
            return pastDaysAgoPacific.ToString("yyyy_MM_dd_HH_mm_ss") + "_PST";
        }

        /// <summary>
        /// Filters overlapping training samples and proposes the remaining samples for training.
        /// </summary>
        /// <param name="newTrainingSamples">The candidate training samples to filter and propose.</param>
        private void ProposeSamplesFromList(List<SampleRecord> newTrainingSamples)
        {
            newTrainingSamples.RemoveAll(sample =>
                Repository.FindOverlapsIn(
                    Repository.TestingSamples,
                    samplesSeconds: 60,
                    sample,
                    sampleSeconds: 3).Any());
            newTrainingSamples.RemoveAll(sample =>
                Repository.FindOverlapsIn(
                    Repository.TrainingSamples,
                    samplesSeconds: 3,
                    sample,
                    sampleSeconds: 3).Any());
            newTrainingSamples.RemoveAll(sample =>
                Repository.FindOverlapsIn(
                    Repository.ProposedTrainingSamples,
                    samplesSeconds: 3,
                    sample,
                    sampleSeconds: 3).Any());
            newTrainingSamples.RemoveAll(sample =>
                Repository.FindOverlapsIn(
                    Repository.RejectedTrainingSamples,
                    samplesSeconds: 3,
                    sample,
                    sampleSeconds: 3).Any());

            Repository.ProposeTrainingSamples(newTrainingSamples);
        }

        protected async void MoreFalseNegatives_Click(object sender, RoutedEventArgs e)
        {
            if (!string.Equals(Category, "resident", StringComparison.OrdinalIgnoreCase))
            {
                return;
            }

            if (Repository.ProposedTrainingSamples.Count(sample => sample.Category == "resident") == 0)
            {
                int days = GetDaysForSelectedTimeRange();

                string timestamp = GetStartTimePSTStringForPastDays(days);
                string result = await RunPythonAsync(@"models\podsai\training\process_false_negatives.py", $"--start {timestamp} --end now --output-dir output/wav/resident --no-append");
                string? trainingCsvSection = DatasetRepository.ExtractCsvSection(
                    result,
                    "Proposed rows for output/csv/training_3s_samples.csv:");


                List<SampleRecord> newTrainingSamples = (trainingCsvSection != null)
                    ? DatasetRepository.LoadSamplesFromText(trainingCsvSection)
                    : new();

                ProposeSamplesFromList(newTrainingSamples);
            }

            NavigationService?.Navigate(new AddTrainingSamplesPage(Repository, Category));
        }

        /// <summary>
        /// Gets the number of days represented by the selected time range.
        /// </summary>
        /// <returns>The selected range in days: 7, 14, 30, 90, or 365; otherwise 0.</returns>
        private int GetDaysForSelectedTimeRange()
        {
            return OneWeekRadio.IsChecked == true ? 7 :
                   TwoWeekRadio.IsChecked == true ? 14 :
                   OneMonthRadio.IsChecked == true ? 30 :
                   ThreeMonthRadio.IsChecked == true ? 90 :
                   OneYearRadio.IsChecked == true ? 365 :
                   0;
        }

        /// <summary>
        /// Gets the number of days in the next smaller time range.
        /// </summary>
        /// <returns>The number of days for the selected time range: 0 for one week or no selection, 7 for two weeks, 14 for one
        /// month, 30 for three months, or 90 for one year.</returns>
        private int GetDaysForNextSmallerTimeRange()
        {
            return OneWeekRadio.IsChecked == true ? 0 :
                   TwoWeekRadio.IsChecked == true ? 7 :
                   OneMonthRadio.IsChecked == true ? 14 :
                   ThreeMonthRadio.IsChecked == true ? 30 :
                   OneYearRadio.IsChecked == true ? 90 :
                   0;
        }

        private void ProposeSamplesFromJson(List<JObject> results)
        {
            List<SampleRecord> newTrainingSamples = DatasetRepository.LoadTrainingSamplesFromJson(results);
            ProposeSamplesFromList(newTrainingSamples);
        }

        /// <summary>
        /// Handles the click event for the "More False Positives" button.  If
        /// there are no proposed training samples for the current category, it
        /// queries the database and proposes new training samples.  Finally,
        /// it navigates to the AddTrainingSamplesPage.
        /// </summary>
        /// <param name="sender">The source of the event.</param>
        /// <param name="e">The event data.</param>
        protected async void MoreFalsePositives_Click(object sender, RoutedEventArgs e)
        {
            // We might have already proposed some training samples for this category
            // for a smaller time range, so we only want to propose new samples if
            // there are no proposed samples for this category that are older than
            // the next smaller time range.
            int mindays = GetDaysForNextSmallerTimeRange();
            DateTime mindaysTimestamp = DateTimeOffset.UtcNow.AddDays(-mindays).UtcDateTime;

            if (Repository.ProposedTrainingSamples.Count(sample => sample.Category == Category && sample.StartTimestampUtc < mindaysTimestamp) == 0)
            {
                int days = GetDaysForSelectedTimeRange();
                string timestamp = GetStartTimeUTCStringForPastDays(days);

                // Query CosmosDB for false positives and propose new training samples.
                var query = new Microsoft.Azure.Cosmos.QueryDefinition(
                    "SELECT TOP 500 * FROM c " +
                    "WHERE c.tags = @category AND c.timestamp > @timestamp " +
                    "AND c.reviewed = true AND c.SRKWFound = \"no\" " +
                    "ORDER BY c.timestamp DESC")
                    .WithParameter("@category", Category)
                    .WithParameter("@timestamp", timestamp);
                try
                {
                    if (App.CosmosDB == null)
                    {
                        LogViewer.AppendError(App.CosmosUnavailableReason);
                        return;
                    }

                    List<JObject> results = await App.CosmosDB.QueryAsync(query);
                    ProposeSamplesFromJson(results);
                }
                catch (Exception ex)
                {
                    LogViewer.AppendError($"CosmosDB query failed: {ex.Message}");
                    return;
                }
            }

            NavigationService?.Navigate(new AddTrainingSamplesPage(Repository, Category));
        }

        public TrainingSamplesPage(DatasetRepository repository, string category)
            : base(repository, repository.TrainingSamples, category)
        {
            InitializeComponent();
        }

        private void SamplesGridControl_RemoveRequested(object sender, SampleRecord sample)
        {
            Repository.RemoveTrainingSample(sample);
        }
    }
}
