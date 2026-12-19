// Copyright (c) PODS-AI contributors
// SPDX-License-Identifier: MIT
using Microsoft.Azure.Cosmos;
using Newtonsoft.Json.Linq;

namespace DatasetManager
{
    public class CosmosDBHelper
    {
        private readonly CosmosClient _client;
        private readonly Container _container;

        public CosmosDBHelper()
        {
            string? connectionString = Environment.GetEnvironmentVariable("AZURE_COSMOS_CONNECTIONSTRING");
            if (string.IsNullOrWhiteSpace(connectionString))
            {
                throw new InvalidOperationException(
                    "AZURE_COSMOS_CONNECTIONSTRING is not set.");
            }

            _client = new CosmosClient(connectionString);
            _container = _client.GetContainer("predictions", "metadata");
        }

        /// <summary>
        /// Executes a Cosmos DB query and returns all matching items.
        /// </summary>
        /// <remarks>The query results are read across all available result pages.</remarks>
        /// <param name="query">The query definition that identifies the items to retrieve.</param>
        /// <returns>A task that represents the asynchronous operation. The task result contains all matching items as JSON
        /// objects.</returns>
        public async Task<List<JObject>> QueryAsync(QueryDefinition query)
        {
            var results = new List<JObject>();

            using FeedIterator<JObject> iterator =
                _container.GetItemQueryIterator<JObject>(query);

            while (iterator.HasMoreResults)
            {
                FeedResponse<JObject> response =
                    await iterator.ReadNextAsync();

                results.AddRange(response);
            }

            return results;
        }

        public void Dispose()
        {
            _client.Dispose();
        }
    }
}
