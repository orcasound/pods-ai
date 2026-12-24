// Copyright (c) PODS-AI contributors
// SPDX-License-Identifier: MIT

using Newtonsoft.Json.Linq;
using System.Windows;

namespace DatasetManager
{
    /// <summary>
    /// Interaction logic for TestingSamplesPage.xaml
    /// </summary>
    public partial class TestingSamplesPage : SamplesPageBase
    {
        protected override LogViewerControl LogViewer => LogViewerControl;
        protected override SamplesGridControl SamplesGrid => SamplesGridControl;
        protected override string WavFolderPath => @"output\testing-wav";

        /// <summary>
        /// Gets the count of false positives for the current category
        /// from the repository's statistics.
        /// </summary>
        public int FalsePositiveCount
        {
            get
            {
                StatsRow? row = Repository.Stats.FirstOrDefault(s => s.Category == Category);
                return (row != null) ? row.TestFalsePositiveCount : 0;
            }
        }

        public bool HasFalsePositives => FalsePositiveCount > 0;

        public TestingSamplesPage(DatasetRepository repository, string category)
            : base(repository, repository.TestingSamples, category)
        {
            InitializeComponent();
        }

        /// <summary>
        /// Gets the start time in Pacific Standard Time (PST) for the past week
        /// and returns it as a formatted string.
        /// </summary>
        /// <returns>A formatted string representing the start time in PST a given number of days ago.</returns>
        private string GetStartTimePSTStringForPastDays(int days)
        {
            TimeZoneInfo pacificZone = TimeZoneInfo.FindSystemTimeZoneById("Pacific Standard Time");
            DateTimeOffset pastDaysAgoPacific =
                TimeZoneInfo.ConvertTime(DateTimeOffset.UtcNow, pacificZone)
                .AddDays(-days);
            return pastDaysAgoPacific.ToString("yyyy_MM_dd_HH_mm_ss") + "_PST";
        }

        private void ProposeSamplesFromJson(List<JObject> results)
        {
            List<SampleRecord> newTestingSamples = DatasetRepository.LoadTestingSamplesFromJson(results);
            ProposeSamplesFromList(newTestingSamples);
        }

        /// <summary>
        /// Proposes new testing samples from the given result string and header.
        /// It extracts the CSV section, loads the samples, and removes any duplicates
        /// that overlap with existing training, proposed, or rejected samples.
        /// </summary>
        /// <param name="result">The result string containing CSV sections.</param>
        /// <param name="header">The header of the CSV section to extract.</param>
        private void ProposeSamplesFromText(string result, string header)
        {
            string? testingCsvSection = DatasetRepository.ExtractCsvSection(result, header);

            List<SampleRecord> newTestingSamples = (testingCsvSection != null)
                   ? DatasetRepository.LoadSamplesFromText(testingCsvSection)
                   : new();

            ProposeSamplesFromList(newTestingSamples);
        }

        /// <summary>
        /// Filters testing sample candidates for overlaps with existing training, testing, proposed, and rejected
        /// samples.
        /// </summary>
        /// <param name="newTestingSamples">The testing samples to filter and propose.</param>
        private void ProposeSamplesFromList(List<SampleRecord> newTestingSamples)
        {
            // Remove any testing samples that overlap any samples already in the training set to avoid duplicates.
            newTestingSamples.RemoveAll(sample =>
                Repository.FindOverlapsIn(
                    Repository.TrainingSamples,
                    samplesSeconds: 3,
                    sample,
                    sampleSeconds: 60).Any());

            // Remove any samples that overlap any samples already in the testing set to avoid duplicates.
            newTestingSamples.RemoveAll(sample =>
                Repository.FindOverlapsIn(
                    Repository.TestingSamples,
                    samplesSeconds: 60,
                    sample,
                    sampleSeconds: 60).Any());

            // Now remove any that overlap with any samples already proposed to avoid duplicates.
            newTestingSamples.RemoveAll(sample =>
                Repository.FindOverlapsIn(
                    Repository.ProposedTestingSamples,
                    samplesSeconds: 60,
                    sample,
                    sampleSeconds: 60).Any());

            // Finally, remove any that overlap with any samples already in the rejected set.
            newTestingSamples.RemoveAll(sample =>
                Repository.FindOverlapsIn(
                    Repository.RejectedTestingSamples,
                    samplesSeconds: 60,
                    sample,
                    sampleSeconds: 60).Any());

            Repository.ProposeTestingSamples(newTestingSamples);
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

        /// <summary>
        /// Handles the click event for the "More False Positives" button.  If
        /// there are no proposed testing samples for the current category, it
        /// queries the database and proposes new testing samples.  Finally,
        /// it navigates to the AddTestingSamplesPage.
        /// </summary>
        /// <param name="sender">The source of the event.</param>
        /// <param name="e">The event data.</param>
        protected async void MoreFalsePositives_Click(object sender, RoutedEventArgs e)
        {
            // We might have already proposed some testing samples for this category
            // for a smaller time range, so we only want to propose new samples if
            // there are no proposed samples for this category that are older than
            // the next smaller time range.
            int mindays = GetDaysForNextSmallerTimeRange();
            DateTime mindaysTimestamp = DateTimeOffset.UtcNow.AddDays(-mindays).UtcDateTime;

            if (Repository.ProposedTestingSamples.Count(sample => sample.Category == Category && sample.StartTimestampUtc < mindaysTimestamp) == 0)
            {
                int days = GetDaysForSelectedTimeRange();
                string timestamp = GetStartTimeUTCStringForPastDays(days);

                // Query CosmosDB for false positives and propose new testing samples.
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

            NavigationService?.Navigate(new AddTestingSamplesPage(Repository, Category));
        }

        /// <summary>
        /// Handles the click event for the "Find more false negatives" button.
        /// It runs the false-negative processor for the testing set, proposes
        /// non-overlapping samples, and navigates to the AddTestingSamplesPage.
        /// </summary>
        /// <param name="sender">The source of the event.</param>
        /// <param name="e">The event data.</param>
        protected async void MoreFalseNegatives_Click(object sender, RoutedEventArgs e)
        {
            if (!string.Equals(Category, "resident", StringComparison.OrdinalIgnoreCase))
            {
                return;
            }

            // We might have already proposed some testing samples for this category
            // for a smaller time range, so we only want to propose new samples if
            // there are no proposed samples for this category that are older than
            // the next smaller time range.
            int mindays = GetDaysForNextSmallerTimeRange();
            DateTime mindaysTimestamp = DateTimeOffset.UtcNow.AddDays(-mindays).UtcDateTime;

            if (Repository.ProposedTestingSamples.Count(sample => sample.Category == "resident" && sample.StartTimestampUtc < mindaysTimestamp) == 0)
            {
                int days = GetDaysForSelectedTimeRange();

                string timestamp = GetStartTimePSTStringForPastDays(days);
                string result = await RunPythonAsync(
                    @"models\podsai\training\process_false_negatives.py",
                    $"--set testing --start {timestamp} --end now --no-append");

                ProposeSamplesFromText(
                    result,
                    "Proposed rows for output/csv/testing_60s_samples.csv:");
            }

            NavigationService?.Navigate(new AddTestingSamplesPage(Repository, Category));
        }

        private bool _enableUpdateTags = true;

        public bool EnableUpdateTags
        {
            get => _enableUpdateTags;
            private set
            {
                if (_enableUpdateTags == value)
                {
                    return;
                }

                _enableUpdateTags = value;
                OnPropertyChanged();
            }
        }

        protected async void UpdateModeratedTags_Click(object sender, RoutedEventArgs e)
        {
            // Read the samples from OrcaHello and update the samples in
            // the repository with the moderated tags from OrcaHello.
            IEnumerable<SampleRecord> filteredSamples = Repository.TestingSamples
                .Where(sample => sample.Category == Category);

            EnableUpdateTags = false;
            try
            {
                await OrcaHelloHelper.UpdateModeratedTagsAsync(filteredSamples);
                Repository.Save();
            }
            finally
            {
                EnableUpdateTags = true;
            }
        }
    }
}
